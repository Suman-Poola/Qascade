//! The statevector engine proper: no Python types, so it can be unit-tested with `cargo test`.
//!
//! Every row of parameter values is simulated independently from the same initial state, so rows
//! run in parallel; within a row all arithmetic is sequential, which makes each row's result
//! independent of the number of threads. Sums across rows are done afterwards, in row order.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use num_complex::Complex64 as C;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

/// A fixed-gate product applied to a row vector: `state @ matrix` or a gather with a phase.
pub enum Right {
    /// Dense `dim x dim` matrix in row-major order: `out[j] = sum_i state[i] * matrix[i, j]`.
    Matrix(Vec<C>),
    /// `out[j] = phase[j] * state[source[j]]` (`source = None` is the identity).
    Gather {
        source: Option<Vec<usize>>,
        phase: Vec<C>,
    },
}

/// A rotation `exp(-i theta / 2 * P)` with `theta = slope * values[column] + offset`.
///
/// On flat little-endian amplitudes `(P psi)[i] = factor[i] * psi[i ^ xmask]`, with
/// `perm[i] = i ^ xmask` (`None` when `P` is diagonal).
pub struct Rotation {
    pub column: usize,
    pub slope: f64,
    pub offset: f64,
    pub factor: Vec<C>,
    pub minus_i_factor: Vec<C>,
    pub perm: Option<Vec<usize>>,
}

/// A fixed `k`-qubit gate applied by contraction, for circuits too large to fuse into one matrix.
///
/// Little-endian: gate-local index `c` has bit `j` equal to the state bit of `qubits[j]`.
pub struct Tensor {
    /// Full-state index offset of each gate-local index `c`.
    scatter: Vec<usize>,
    /// Bits of the gate's qubits.
    mask: usize,
    /// The `2**k x 2**k` matrix, row-major, and its conjugate transpose.
    forward: Vec<C>,
    backward: Vec<C>,
}

impl Tensor {
    pub fn new(qubits: &[usize], forward: Vec<C>, backward: Vec<C>) -> Result<Self, String> {
        let k = qubits.len();
        if k == 0 || k > 10 {
            return Err("a tensor step needs between 1 and 10 qubits".into());
        }
        let size = 1usize << k;
        if forward.len() != size * size || backward.len() != size * size {
            return Err(format!("a {k}-qubit gate needs a {size} x {size} matrix"));
        }
        if qubits.iter().any(|&q| q >= usize::BITS as usize - 1) {
            return Err("qubit index is out of range".into());
        }
        let mask = qubits.iter().fold(0usize, |m, &q| m | (1usize << q));
        if mask.count_ones() as usize != k {
            return Err("the qubits of a gate must be distinct".into());
        }
        let scatter = (0..size)
            .map(|c| {
                qubits
                    .iter()
                    .enumerate()
                    .fold(0usize, |acc, (j, &q)| acc | (((c >> j) & 1) << q))
            })
            .collect();
        Ok(Tensor {
            scatter,
            mask,
            forward,
            backward,
        })
    }

    fn apply(&self, inverse: bool, state: &mut [C]) {
        let matrix = if inverse {
            &self.backward
        } else {
            &self.forward
        };
        let size = self.scatter.len();
        let mut gathered = vec![zero(); size];
        for base in 0..state.len() {
            if base & self.mask != 0 {
                continue;
            }
            for (x, offset) in gathered.iter_mut().zip(&self.scatter) {
                *x = state[base | offset];
            }
            for (row, offset) in matrix.chunks_exact(size).zip(&self.scatter) {
                let mut acc = zero();
                for (m, x) in row.iter().zip(&gathered) {
                    acc += *m * *x;
                }
                state[base | offset] = acc;
            }
        }
    }
}

pub enum Step {
    Rotation(Rotation),
    Fixed { forward: Right, backward: Right },
    Tensor(Tensor),
}

/// A sparse matrix in compressed-sparse-row form.
pub struct Csr {
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<C>,
}

/// Working vectors of one thread, reused across rows.
pub struct Scratch {
    psi: Vec<C>,
    lam: Vec<C>,
    tmp: Vec<C>,
    obs: Vec<C>,
    keep: Vec<C>,
}

impl Scratch {
    fn new(dim: usize) -> Self {
        let zeros = vec![zero(); dim];
        Scratch {
            psi: zeros.clone(),
            lam: zeros.clone(),
            tmp: zeros.clone(),
            obs: zeros.clone(),
            keep: zeros,
        }
    }
}

/// A circuit prepared for simulation, shared by all calls.
pub struct Core {
    pub num_qubits: usize,
    pub dim: usize,
    pub initial: Vec<C>,
    pub steps: Vec<Step>,
    pub observables: Vec<Csr>,
}

type PoolCache = Mutex<HashMap<usize, Arc<ThreadPool>>>;

fn pool_cache() -> &'static PoolCache {
    static CACHE: OnceLock<PoolCache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// A Rayon pool of exactly `threads` threads, shared by every program that asks for that size.
pub fn thread_pool(threads: usize) -> Result<Arc<ThreadPool>, String> {
    let mut cache = pool_cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pool) = cache.get(&threads) {
        return Ok(Arc::clone(pool));
    }
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("qascade-rust-{i}"))
        .build()
        .map_err(|e| format!("cannot start {threads} threads: {e}"))?;
    let pool = Arc::new(pool);
    cache.insert(threads, Arc::clone(&pool));
    Ok(pool)
}

/// Fill `out` (rows of `stride` numbers) with `f(row, row_out, scratch)`, rows in parallel.
fn par_rows<F>(pool: Option<&ThreadPool>, dim: usize, out: &mut [f64], stride: usize, f: &F)
where
    F: Fn(usize, &mut [f64], &mut Scratch) + Sync,
{
    if stride == 0 || out.is_empty() {
        return;
    }
    let rows = out.len() / stride;
    let threads = pool.map_or_else(rayon::current_num_threads, ThreadPool::current_num_threads);
    let per_chunk = rows.div_ceil(4 * threads).max(1);
    let work = |out: &mut [f64]| {
        out.par_chunks_mut(per_chunk * stride)
            .enumerate()
            .for_each(|(c, chunk)| {
                let mut scratch = Scratch::new(dim);
                for (r, row_out) in chunk.chunks_mut(stride).enumerate() {
                    f(c * per_chunk + r, row_out, &mut scratch);
                }
            });
    };
    match pool {
        Some(pool) => pool.install(|| work(out)),
        None => work(out),
    }
}

fn zero() -> C {
    C::new(0.0, 0.0)
}

/// Arguments that select the rows and the differentiated parameters of a gradient call.
pub struct Request<'a> {
    /// Parameter values, row-major with `p` columns.
    pub values: &'a [f64],
    pub p: usize,
    /// Gradient index of each parameter column, or -1.
    pub position: &'a [i64],
    /// Number of gradient columns.
    pub g: usize,
}

impl Core {
    /// Check array sizes and indices, so that no later step can index out of range.
    pub fn validate(&self) -> Result<(), String> {
        let dim = self.dim;
        if self.num_qubits < 1 || self.num_qubits > 30 || dim != 1usize << self.num_qubits {
            return Err(format!("num_qubits={} is out of range", self.num_qubits));
        }
        if self.initial.len() != dim {
            return Err(format!(
                "initial state has {} amplitudes, expected {dim}",
                self.initial.len()
            ));
        }
        let check_perm = |perm: &Option<Vec<usize>>, what: &str| -> Result<(), String> {
            match perm {
                Some(p) if p.len() != dim || p.iter().any(|&i| i >= dim) => Err(format!(
                    "{what}: a permutation must have {dim} entries below {dim}"
                )),
                _ => Ok(()),
            }
        };
        for (i, step) in self.steps.iter().enumerate() {
            match step {
                Step::Rotation(r) => {
                    if r.factor.len() != dim || r.minus_i_factor.len() != dim {
                        return Err(format!("step {i}: factor must have {dim} entries"));
                    }
                    check_perm(&r.perm, &format!("step {i}"))?;
                }
                Step::Tensor(t) => {
                    if t.mask >= dim || t.scatter.iter().any(|&o| o >= dim) {
                        return Err(format!("step {i}: a gate qubit is outside the circuit"));
                    }
                }
                Step::Fixed { forward, backward } => {
                    for right in [forward, backward] {
                        match right {
                            Right::Matrix(m) if m.len() != dim * dim => {
                                return Err(format!("step {i}: matrix must be {dim} x {dim}"));
                            }
                            Right::Gather { source, phase } => {
                                if phase.len() != dim {
                                    return Err(format!("step {i}: phase must have {dim} entries"));
                                }
                                check_perm(source, &format!("step {i}"))?;
                            }
                            Right::Matrix(_) => {}
                        }
                    }
                }
            }
        }
        if self.observables.is_empty() {
            return Err("at least one observable is required".into());
        }
        for (k, o) in self.observables.iter().enumerate() {
            let bad_ptr = o.indptr.len() != dim + 1
                || o.indptr[0] != 0
                || o.indptr.windows(2).any(|w| w[0] > w[1])
                || o.indptr[dim] != o.indices.len()
                || o.indices.len() != o.data.len();
            if bad_ptr || o.indices.iter().any(|&j| j >= dim) {
                return Err(format!(
                    "observable {k} is not a valid {dim} x {dim} CSR matrix"
                ));
            }
        }
        Ok(())
    }

    /// Indices of the rotation steps whose column has a gradient position.
    pub fn needed(&self, position: &[i64]) -> Vec<usize> {
        self.steps
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s {
                Step::Rotation(r) if position[r.column] >= 0 => Some(i),
                _ => None,
            })
            .collect()
    }

    fn rotate(rot: &Rotation, state: &mut Vec<C>, tmp: &mut Vec<C>, theta: f64) {
        let c = (0.5 * theta).cos();
        let s = (0.5 * theta).sin();
        match &rot.perm {
            None => {
                // Diagonal Pauli: one phase per amplitude, exp(-i theta/2 * (+-1)).
                for (a, m) in state.iter_mut().zip(&rot.minus_i_factor) {
                    *a *= C::new(c + s * m.re, s * m.im);
                }
            }
            Some(perm) => {
                for (i, out) in tmp.iter_mut().enumerate() {
                    let m = rot.minus_i_factor[i];
                    let moved = state[perm[i]] * C::new(s * m.re, s * m.im);
                    *out = state[i] * c + moved;
                }
                std::mem::swap(state, tmp);
            }
        }
    }

    fn right_multiply(right: &Right, dim: usize, state: &mut Vec<C>, tmp: &mut Vec<C>) {
        match right {
            Right::Matrix(m) => {
                tmp.fill(zero());
                for (i, &x) in state.iter().enumerate() {
                    let row = &m[i * dim..(i + 1) * dim];
                    for (o, &r) in tmp.iter_mut().zip(row) {
                        *o += x * r;
                    }
                }
                std::mem::swap(state, tmp);
            }
            Right::Gather {
                source: None,
                phase,
            } => {
                for (a, p) in state.iter_mut().zip(phase) {
                    *a *= *p;
                }
            }
            Right::Gather {
                source: Some(src),
                phase,
            } => {
                for (j, out) in tmp.iter_mut().enumerate() {
                    *out = state[src[j]] * phase[j];
                }
                std::mem::swap(state, tmp);
            }
        }
    }

    fn apply(
        &self,
        step: &Step,
        inverse: bool,
        values: &[f64],
        state: &mut Vec<C>,
        tmp: &mut Vec<C>,
    ) {
        match step {
            Step::Rotation(r) => {
                let theta = r.slope * values[r.column] + r.offset;
                Self::rotate(r, state, tmp, if inverse { -theta } else { theta });
            }
            Step::Fixed { forward, backward } => {
                let right = if inverse { backward } else { forward };
                Self::right_multiply(right, self.dim, state, tmp);
            }
            Step::Tensor(t) => t.apply(inverse, state),
        }
    }

    /// Run steps `start..stop` on `s.psi`.
    fn forward(&self, values: &[f64], s: &mut Scratch, start: usize, stop: usize) {
        for step in &self.steps[start..stop] {
            self.apply(step, false, values, &mut s.psi, &mut s.tmp);
        }
    }

    fn matvec(op: &Csr, x: &[C], out: &mut [C]) {
        for (r, o) in out.iter_mut().enumerate() {
            let mut acc = zero();
            for p in op.indptr[r]..op.indptr[r + 1] {
                acc += op.data[p] * x[op.indices[p]];
            }
            *o = acc;
        }
    }

    /// `Re <psi|phi>` as a sum of real parts plus a sum of imaginary parts, as the NumPy engine.
    fn real_overlap(psi: &[C], phi: &[C]) -> f64 {
        let mut re = 0.0;
        let mut im = 0.0;
        for (a, b) in psi.iter().zip(phi) {
            re += a.re * b.re;
            im += a.im * b.im;
        }
        re + im
    }

    /// Adjoint pass from `s.psi` (final state) and `s.lam = O psi`; adds to `grad`.
    fn backward(
        &self,
        values: &[f64],
        needed: &[usize],
        position: &[i64],
        s: &mut Scratch,
        grad: &mut [f64],
    ) {
        let Some(&first) = needed.first() else {
            return;
        };
        let mut remaining = needed.len();
        for i in (first..self.steps.len()).rev() {
            let step = &self.steps[i];
            if remaining > 0 && needed[remaining - 1] == i {
                remaining -= 1;
                if let Step::Rotation(r) = step {
                    // d<O>/d(theta) = Im <lambda| P |psi> for exp(-i theta/2 P).
                    let mut a = 0.0;
                    let mut b = 0.0;
                    for (k, l) in s.lam.iter().enumerate() {
                        let source = r.perm.as_ref().map_or(k, |perm| perm[k]);
                        let moved = r.factor[k] * s.psi[source];
                        a += l.re * moved.im;
                        b += l.im * moved.re;
                    }
                    grad[position[r.column] as usize] += r.slope * (a - b);
                }
            }
            if i == first {
                break;
            }
            self.apply(step, true, values, &mut s.psi, &mut s.tmp);
            self.apply(step, true, values, &mut s.lam, &mut s.tmp);
        }
    }

    /// Expectation values of every observable for each row of `values`, into `out` (n x K).
    pub fn expectation(
        &self,
        pool: Option<&ThreadPool>,
        values: &[f64],
        p: usize,
        out: &mut [f64],
    ) {
        let k = self.observables.len();
        par_rows(pool, self.dim, out, k, &|row, o, s| {
            s.psi.copy_from_slice(&self.initial);
            self.forward(&values[row * p..(row + 1) * p], s, 0, self.steps.len());
            for (j, op) in self.observables.iter().enumerate() {
                Self::matvec(op, &s.psi, &mut s.obs);
                o[j] = Self::real_overlap(&s.psi, &s.obs);
            }
        });
    }

    /// States after steps `0..stop` for each row, as real and imaginary parts, row after row.
    pub fn states(
        &self,
        pool: Option<&ThreadPool>,
        values: &[f64],
        p: usize,
        stop: usize,
        out: &mut [f64],
    ) {
        par_rows(pool, self.dim, out, 2 * self.dim, &|row, o, s| {
            s.psi.copy_from_slice(&self.initial);
            self.forward(&values[row * p..(row + 1) * p], s, 0, stop);
            for (j, a) in s.psi.iter().enumerate() {
                o[2 * j] = a.re;
                o[2 * j + 1] = a.im;
            }
        });
    }

    /// Per row: the K values, then the K x G gradients, into `out`.
    pub fn value_and_gradient(&self, pool: Option<&ThreadPool>, req: &Request, out: &mut [f64]) {
        let Request {
            values,
            p,
            position,
            g,
        } = *req;
        let k = self.observables.len();
        let needed = self.needed(position);
        par_rows(pool, self.dim, out, k * (1 + g), &|row, o, s| {
            let vals = &values[row * p..(row + 1) * p];
            s.psi.copy_from_slice(&self.initial);
            self.forward(vals, s, 0, self.steps.len());
            let (value, grad) = o.split_at_mut(k);
            grad.fill(0.0);
            // The state and lambda = O_k psi are propagated backwards together, once per
            // observable, from the same final state.
            if k > 1 && !needed.is_empty() {
                s.keep.copy_from_slice(&s.psi);
            }
            for (j, op) in self.observables.iter().enumerate() {
                if j > 0 && !needed.is_empty() {
                    s.psi.copy_from_slice(&s.keep);
                }
                Self::matvec(op, &s.psi, &mut s.lam);
                value[j] = Self::real_overlap(&s.psi, &s.lam);
                self.backward(vals, &needed, position, s, &mut grad[j * g..(j + 1) * g]);
            }
        });
    }

    /// Values (n x K) and the sum over rows of the gradient of `sum_k weights[i, k] O_k`.
    ///
    /// Per-row gradients are computed in parallel into a buffer and summed in row order, so the
    /// result does not depend on the number of threads.
    pub fn value_and_weighted_gradient(
        &self,
        pool: Option<&ThreadPool>,
        req: &Request,
        weights: &[f64],
        value_out: &mut [f64],
        grad_out: &mut [f64],
    ) {
        let Request {
            values,
            p,
            position,
            g,
        } = *req;
        let k = self.observables.len();
        let needed = self.needed(position);
        let mut rows = vec![0.0; (value_out.len() / k) * (k + g)];
        par_rows(pool, self.dim, &mut rows, k + g, &|row, o, s| {
            let vals = &values[row * p..(row + 1) * p];
            let w = &weights[row * k..(row + 1) * k];
            s.psi.copy_from_slice(&self.initial);
            self.forward(vals, s, 0, self.steps.len());
            let (value, grad) = o.split_at_mut(k);
            grad.fill(0.0);
            s.lam.fill(zero());
            for (j, op) in self.observables.iter().enumerate() {
                Self::matvec(op, &s.psi, &mut s.obs);
                value[j] = Self::real_overlap(&s.psi, &s.obs);
                for (l, a) in s.lam.iter_mut().zip(&s.obs) {
                    *l += *a * w[j];
                }
            }
            self.backward(vals, &needed, position, s, grad);
        });
        grad_out.fill(0.0);
        for row in rows.chunks_exact(k + g) {
            for (d, v) in grad_out.iter_mut().zip(&row[k..]) {
                *d += *v;
            }
        }
        for (dst, row) in value_out.chunks_exact_mut(k).zip(rows.chunks_exact(k + g)) {
            dst.copy_from_slice(&row[..k]);
        }
    }

    /// Gradient (m x G) of observable `observable` for each of the given states at step `start`,
    /// all with the same `values` row for the steps from `start` on.
    pub fn adjoint_from_states(
        &self,
        pool: Option<&ThreadPool>,
        req: &Request,
        states: &[C],
        start: usize,
        observable: usize,
        out: &mut [f64],
    ) {
        let Request {
            values,
            position,
            g,
            ..
        } = *req;
        let needed = self.needed(position);
        let op = &self.observables[observable];
        par_rows(pool, self.dim, out, g, &|row, o, s| {
            s.psi
                .copy_from_slice(&states[row * self.dim..(row + 1) * self.dim]);
            self.forward(values, s, start, self.steps.len());
            Self::matvec(op, &s.psi, &mut s.lam);
            o.fill(0.0);
            self.backward(values, &needed, position, s, o);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> C {
        C::new(re, im)
    }

    fn request<'a>(values: &'a [f64], position: &'a [i64], g: usize) -> Request<'a> {
        Request {
            values,
            p: 1,
            position,
            g,
        }
    }

    /// Z on one qubit as CSR.
    fn z_op() -> Csr {
        Csr {
            indptr: vec![0, 1, 2],
            indices: vec![0, 1],
            data: vec![c(1.0, 0.0), c(-1.0, 0.0)],
        }
    }

    fn ry_core() -> Core {
        // RY(theta) = exp(-i theta/2 Y); (Y psi)[i] = factor[i] psi[i ^ 1], factor = (-i, +i).
        let factor = vec![c(0.0, -1.0), c(0.0, 1.0)];
        let minus_i_factor = factor.iter().map(|f| c(f.im, -f.re)).collect();
        Core {
            num_qubits: 1,
            dim: 2,
            initial: vec![c(1.0, 0.0), c(0.0, 0.0)],
            steps: vec![Step::Rotation(Rotation {
                column: 0,
                slope: 1.0,
                offset: 0.0,
                factor,
                minus_i_factor,
                perm: Some(vec![1, 0]),
            })],
            observables: vec![z_op()],
        }
    }

    #[test]
    fn single_rotation_value_and_gradient() {
        let core = ry_core();
        core.validate().unwrap();
        let values = [0.3, 1.1];
        let mut out = [0.0; 4];
        core.value_and_gradient(None, &request(&values, &[0], 1), &mut out);
        // <Z> = cos(theta), d/dtheta = -sin(theta); each row is [value, gradient].
        for (r, theta) in values.iter().enumerate() {
            assert!((out[2 * r] - theta.cos()).abs() < 1e-15);
            assert!((out[2 * r + 1] + theta.sin()).abs() < 1e-15);
        }
        let mut expect = [0.0; 2];
        core.expectation(None, &values, 1, &mut expect);
        assert!((expect[0] - 0.3f64.cos()).abs() < 1e-15);
    }

    #[test]
    fn dense_step_is_applied_as_right_multiplication() {
        // X as the dense right-multiplier [[0, 1], [1, 0]]; its inverse is the same matrix.
        let x = vec![c(0.0, 0.0), c(1.0, 0.0), c(1.0, 0.0), c(0.0, 0.0)];
        let mut core = ry_core();
        core.steps.insert(
            0,
            Step::Fixed {
                forward: Right::Matrix(x.clone()),
                backward: Right::Matrix(x),
            },
        );
        core.validate().unwrap();
        let mut out = [0.0; 1];
        core.expectation(None, &[0.4], 1, &mut out);
        // X|0> = |1>, then RY(0.4) gives <Z> = -cos(0.4).
        assert!((out[0] + 0.4f64.cos()).abs() < 1e-15);
    }

    #[test]
    fn gather_step_with_phase() {
        // out[j] = phase[j] * state[src[j]] with src = [1, 0], phase = [1, i]: |0> -> i|1>.
        let forward = Right::Gather {
            source: Some(vec![1, 0]),
            phase: vec![c(1.0, 0.0), c(0.0, 1.0)],
        };
        let backward = Right::Gather {
            source: Some(vec![1, 0]),
            phase: vec![c(0.0, -1.0), c(1.0, 0.0)],
        };
        let mut core = ry_core();
        core.steps.insert(0, Step::Fixed { forward, backward });
        core.validate().unwrap();
        let mut states = [0.0; 4];
        core.states(None, &[0.7], 1, 1, &mut states);
        assert_eq!(states, [0.0, 0.0, 0.0, 1.0]);
        let mut out = [0.0; 1];
        core.expectation(None, &[0.7], 1, &mut out);
        assert!((out[0] + 0.7f64.cos()).abs() < 1e-15);
    }

    #[test]
    fn tensor_step_acts_on_the_named_qubit_and_inverts() {
        // CX with control qubit 1 and target qubit 0 on two qubits, as a 4 x 4 gate matrix with
        // gate-local bit 0 = qubits[0] = 1 (control) and bit 1 = qubits[1] = 0 (target).
        let (o, l) = (c(1.0, 0.0), c(0.0, 0.0));
        // Local index c = control + 2 * target; the target flips when the control is set.
        #[rustfmt::skip]
        let cx = vec![
            o, l, l, l,
            l, l, l, o,
            l, l, o, l,
            l, o, l, l,
        ];
        let t = Tensor::new(&[1, 0], cx.clone(), cx).unwrap();
        // |q1 q0> = |10> (index 2) -> |11> (index 3); |11> -> |10>; |01> stays.
        for (from, to) in [(2usize, 3usize), (3, 2), (1, 1), (0, 0)] {
            for inverse in [false, true] {
                let mut state = vec![zero(); 4];
                state[from] = c(0.5, -0.25);
                t.apply(inverse, &mut state);
                assert_eq!(state[to], c(0.5, -0.25));
            }
        }
        assert!(Tensor::new(&[1, 1], vec![zero(); 16], vec![zero(); 16]).is_err());
    }

    #[test]
    fn weighted_gradient_does_not_depend_on_threads() {
        let core = ry_core();
        let values: Vec<f64> = (0..50).map(|i| 0.1 * f64::from(i)).collect();
        let weights: Vec<f64> = (0..50).map(|i| 1.0 + 0.01 * f64::from(i)).collect();
        let run = |threads: usize| {
            let pool = thread_pool(threads).unwrap();
            let mut v = vec![0.0; 50];
            let mut g = [0.0; 1];
            let req = request(&values, &[0], 1);
            core.value_and_weighted_gradient(Some(&pool), &req, &weights, &mut v, &mut g);
            g[0]
        };
        let expected: f64 = values.iter().zip(&weights).map(|(t, w)| -w * t.sin()).sum();
        assert!((run(1) - expected).abs() < 1e-12);
        assert_eq!(run(1).to_bits(), run(3).to_bits());
    }
}
