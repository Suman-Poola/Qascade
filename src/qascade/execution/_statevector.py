"""Built-in batched NumPy statevector simulator with adjoint gradients."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from qiskit.quantum_info import Operator

from qascade.exceptions import NotSupportedError
from qascade.execution._analysis import (
    ROTATION_GATES,
    InstructionInfo,
    Rotation,
    analyze_circuit,
    check_observables,
    count_measurement_bases,
)
from qascade.execution._base import CompiledCircuit, ExpectationEngine, _positive_int
from qascade.execution._rust import (
    check_backend,
    check_num_threads,
    load_rust,
    resolve_backend,
    rust_problem,
)

__all__ = ["StatevectorCompiledCircuit", "StatevectorEngine"]

#: Upper bound on amplitudes per state array when ``max_batch_size`` is None: 2**22 complex128
#: numbers are 64 MiB; the backward pass holds a stacked array twice that size.
_AUTO_AMPLITUDES = 2**22
#: Preferred amplitudes per chunk when ``max_batch_size`` is None: small enough that a chunk's
#: working set stays in cache, which makes every gate several times faster than on one big array.
_CACHE_AMPLITUDES = 2**14
#: Fewest samples per automatic chunk, so that the per-gate Python overhead stays amortised.
_MIN_CHUNK = 16

#: Batch collapse (see ``_value_and_weighted_gradient``) is used when the batch has at least
#: ``_COLLAPSE_ROWS_PER_AMPLITUDE * 2**n_qubits`` rows (times ``(K + 1) / 2`` with ``K``
#: observables, because collapse is repeated for each of them). Collapse costs O(rows * 4**n) to
#: build the density matrix, an eigendecomposition and an adjoint pass on up to 2**n vectors,
#: against an adjoint pass on every row. Measured for the default QCNN at 4, 6 and 8 qubits: slower
#: at 1x, roughly break-even at 2x and consistently faster from 4x. With K observables the
#: measured break-even is about 4, 8 and 14 times 2**n rows for K = 1, 3 and 6.
_COLLAPSE_ROWS_PER_AMPLITUDE = 4.0
#: Eigenvalues of the collapsed density matrix with ``|lambda| <= tol * max|lambda|`` are dropped.
#: Rounding in ``eigh`` is about 1e-16 relative to the largest eigenvalue, so 1e-14 removes only
#: noise and changes the gradient by at most the same relative amount.
_COLLAPSE_EIGENVALUE_TOL = 1e-14

_Complex = NDArray[np.complex128]
_Float = NDArray[np.float64]


#: Up to this many qubits, runs of consecutive fixed gates are fused into one dense matrix.
#: Above it, only runs of permutation-and-phase gates are fused (see ``_MonomialStep``).
_DENSE_MAX_QUBITS = 6


class _TensorStep:
    """A fixed k-qubit unitary applied by tensor contraction to states of shape (B, 2**N)."""

    __slots__ = ("adjoint", "axes", "matrix", "num_axes", "qubits", "shape", "tensor")

    def __init__(self, matrix: _Complex, qubits: tuple[int, ...], num_qubits: int) -> None:
        k = len(qubits)
        self.matrix = matrix
        self.qubits = qubits
        shape = (2,) * (2 * k)
        self.tensor = np.ascontiguousarray(matrix.reshape(shape))
        self.adjoint = np.ascontiguousarray(matrix.conj().T.reshape(shape))
        # Little-endian: qubit q is bit q of the flat index, i.e. axis N - q of (B, 2, ..., 2).
        # The matrix's input axes are its gate qubits in reverse order.
        self.axes = tuple(num_qubits - q for q in reversed(qubits))
        self.num_axes = k
        self.shape = (2,) * num_qubits

    def apply(self, state: _Complex, inverse: bool) -> _Complex:
        k = self.num_axes
        batch = state.shape[0]
        tensor = self.adjoint if inverse else self.tensor
        view = state.reshape((batch, *self.shape))
        out = np.tensordot(tensor, view, axes=(tuple(range(k, 2 * k)), self.axes))
        out = np.moveaxis(out, tuple(range(k)), self.axes)
        return np.ascontiguousarray(out).reshape(batch, -1)


class _RightMultiply:
    """``state @ right`` for a full matrix, specialised when ``right`` is monomial.

    Most fixed gates (cx, cz, swap, x, s, t, ccx, constant rz, ...) and their products have one
    non-zero entry per column; then the product is a gather and a phase, much cheaper than a
    complex matrix product.
    """

    __slots__ = ("matrix", "perm", "phase")

    def __init__(self, right: _Complex) -> None:
        nonzero = right != 0
        self.matrix: _Complex | None = None
        self.perm: NDArray[np.intp] | None = None
        self.phase: _Complex | None = None
        if np.all(nonzero.sum(axis=0) == 1):
            source = np.argmax(nonzero, axis=0)
            columns = np.arange(right.shape[1])
            self.phase = np.ascontiguousarray(right[source, columns])
            if not np.array_equal(source, columns):
                self.perm = source
        else:
            self.matrix = np.ascontiguousarray(right)

    def apply(self, state: _Complex) -> _Complex:
        if self.matrix is not None:
            return state @ self.matrix
        assert self.phase is not None
        if self.perm is not None:
            return state[:, self.perm] * self.phase
        return state * self.phase


class _DenseStep:
    """A run of fixed gates fused into one full matrix U, applied as ``state @ U.T``."""

    __slots__ = ("backward", "forward")

    def __init__(self, right: _Complex) -> None:
        # ``right`` is U.T; the inverse U^dagger acts as ``state @ conj(U)``.
        self.forward = _RightMultiply(right)
        self.backward = _RightMultiply(right.T.conj())

    def apply(self, state: _Complex, inverse: bool) -> _Complex:
        return (self.backward if inverse else self.forward).apply(state)


class _MonomialStep:
    """A run of permutation-and-phase gates: ``out[:, j] = phase[j] * state[:, source[j]]``.

    Any product of cx, cz, swap, x, s, t, ccx, constant rz, ... is one gather and one phase
    vector of length ``2**n``, however many qubits there are; no dense matrix is built.
    """

    __slots__ = ("backward", "forward")

    def __init__(self, source: NDArray[np.intp], phase: _Complex) -> None:
        inverse = np.argsort(source)
        self.forward = self._compact(source, phase)
        self.backward = self._compact(inverse, phase.conj()[inverse])

    @staticmethod
    def _compact(
        source: NDArray[np.intp], phase: _Complex
    ) -> tuple[NDArray[np.intp] | None, _Complex]:
        identity = np.array_equal(source, np.arange(len(source)))
        return (None if identity else source), np.ascontiguousarray(phase)

    def apply(self, state: _Complex, inverse: bool) -> _Complex:
        source, phase = self.backward if inverse else self.forward
        if source is None:
            return state * phase
        return state[:, source] * phase


def _monomial_gate(step: _TensorStep, num_qubits: int) -> tuple[NDArray[np.intp], _Complex] | None:
    """Return the (source, phase) pair of a fixed gate on all qubits, or None if not monomial."""
    matrix = step.matrix
    nonzero = matrix != 0
    if not (np.all(nonzero.sum(axis=0) == 1) and np.all(nonzero.sum(axis=1) == 1)):
        return None
    k = len(step.qubits)
    column = np.argmax(nonzero, axis=1)  # the only input that feeds each output row
    local_phase = matrix[np.arange(2**k), column]
    index = np.arange(2**num_qubits)
    local = np.zeros_like(index)
    mask = 0
    for j, qubit in enumerate(step.qubits):
        local |= ((index >> qubit) & 1) << j
        mask |= 1 << qubit
    scatter = np.zeros(2**k, dtype=index.dtype)
    for j, qubit in enumerate(step.qubits):
        scatter |= ((np.arange(2**k) >> j) & 1) << qubit
    source = (index & ~mask) | scatter[column[local]]
    return source, np.ascontiguousarray(local_phase[local])


class _RotationStep:
    """``exp(-i theta / 2 * P)`` for a Pauli string P, with a per-sample angle.

    On flat little-endian amplitudes ``(P psi)[i] = factor[i] * psi[i ^ xmask]``.
    """

    __slots__ = ("column", "factor", "minus_i_factor", "offset", "perm", "slope")

    def __init__(self, rotation: Rotation, num_qubits: int) -> None:
        index = np.arange(2**num_qubits)
        factor: _Complex = np.ones(2**num_qubits, dtype=np.complex128)
        xmask = 0
        for qubit, letter in zip(rotation.qubits, rotation.paulis, strict=True):
            bit = (index >> qubit) & 1
            if letter == "Z":
                factor = factor * (1 - 2 * bit)
            elif letter == "Y":
                # (Y psi)[b] = y(b) psi[1 - b] with y = (-i, +i).
                factor = factor * np.where(bit == 1, 1j, -1j)
                xmask |= 1 << qubit
            else:  # "X"
                xmask |= 1 << qubit
        self.factor = factor
        self.minus_i_factor = -1j * factor
        self.perm = (index ^ xmask) if xmask else None
        self.column = rotation.parameter_index
        self.slope = rotation.coefficient
        self.offset = rotation.offset

    def angles(self, values: _Float, constant: NDArray[np.bool_]) -> float | _Float:
        """Per-sample angles, or one scalar angle if the column is the same for all samples."""
        if constant[self.column]:
            return float(self.slope * values[0, self.column] + self.offset)
        return self.slope * values[:, self.column] + self.offset

    def pauli(self, state: _Complex) -> _Complex:
        if self.perm is not None:
            return self.factor * state[:, self.perm]
        return self.factor * state

    def apply(self, state: _Complex, theta: float | _Float) -> _Complex:
        """Rotate ``state`` in place and return it."""
        if isinstance(theta, float):
            c = np.cos(0.5 * theta)
            s = np.sin(0.5 * theta)
            if self.perm is None:
                # Diagonal Pauli: a single phase multiplication, exp(-i theta/2 * (+-1)).
                state *= c + s * self.minus_i_factor
                return state
            moved = state[:, self.perm]
            moved *= s * self.minus_i_factor
        else:
            half = 0.5 * theta[:, None]
            c = np.cos(half)
            s = np.sin(half)
            if self.perm is None:
                state *= c + s * self.minus_i_factor
                return state
            moved = state[:, self.perm]
            moved *= s
            moved *= self.minus_i_factor
        state *= c
        state += moved
        return state


_Step = _TensorStep | _DenseStep | _MonomialStep | _RotationStep


def _rust_perm(perm: NDArray[np.intp] | None) -> NDArray[np.int64] | None:
    return None if perm is None else np.ascontiguousarray(perm, dtype=np.int64)


def _rust_right(
    right: _RightMultiply | tuple[NDArray[np.intp] | None, _Complex],
) -> tuple[Any, ...]:
    """Return a right-multiplication in the layout of ``qascade_rust.Program``."""
    if isinstance(right, tuple):  # a monomial step's (source, phase)
        return ("gather", _rust_perm(right[0]), np.ascontiguousarray(right[1]))
    if right.matrix is not None:
        return ("matrix", np.ascontiguousarray(right.matrix))
    assert right.phase is not None
    return ("gather", _rust_perm(right.perm), np.ascontiguousarray(right.phase))


def _rust_step(step: _Step) -> tuple[Any, ...]:
    """Return a compiled step in the layout of ``qascade_rust.Program``."""
    if isinstance(step, _RotationStep):
        return (
            "rotation",
            int(step.column),
            float(step.slope),
            float(step.offset),
            np.ascontiguousarray(step.factor),
            _rust_perm(step.perm),
        )
    if isinstance(step, (_DenseStep, _MonomialStep)):
        return ("fixed", _rust_right(step.forward), _rust_right(step.backward))
    if isinstance(step, _TensorStep):
        return (
            "tensor",
            np.asarray(step.qubits, dtype=np.int64),
            np.ascontiguousarray(step.matrix),
            np.ascontiguousarray(step.matrix.conj().T),
        )
    raise TypeError(f"unexpected step {type(step).__name__}")  # pragma: no cover


def _fuse(steps: list[_Step], dim: int) -> list[_Step]:
    """Merge each run of consecutive fixed gates into one dense matrix."""
    fused: list[_Step] = []
    right: _Complex | None = None
    for step in steps:
        if isinstance(step, _TensorStep):
            # Applying the gate to the rows of U.T gives (gate U).T.
            base = np.eye(dim, dtype=np.complex128) if right is None else right
            right = step.apply(base, inverse=False)
            continue
        if right is not None:
            fused.append(_DenseStep(right))
            right = None
        fused.append(step)
    if right is not None:
        fused.append(_DenseStep(right))
    return fused


def _fuse_monomial(steps: list[_Step], num_qubits: int) -> list[_Step]:
    """Merge each run of consecutive monomial fixed gates into one gather-and-phase step."""
    fused: list[_Step] = []
    run: tuple[NDArray[np.intp], _Complex] | None = None
    for step in steps:
        pair = _monomial_gate(step, num_qubits) if isinstance(step, _TensorStep) else None
        if pair is not None:
            source, phase = pair
            # Output j takes the earlier run's output source[j], then this gate's phase.
            run = pair if run is None else (run[0][source], phase * run[1][source])
            continue
        if run is not None:
            fused.append(_MonomialStep(*run))
            run = None
        fused.append(step)
    if run is not None:
        fused.append(_MonomialStep(*run))
    return fused


def _fixed_matrix(info: InstructionInfo) -> _Complex:
    operation = info.operation
    try:
        matrix = operation.to_matrix()
    except Exception:
        try:
            matrix = Operator(operation).data
        except Exception as exc:
            raise NotSupportedError(
                f"StatevectorEngine cannot simulate instruction '{info.name}' (instruction "
                f"{info.position}, qubits {list(info.qubits)}): it has no unitary matrix "
                f"({exc}). Remove or decompose it, or use a PrimitiveEngine with an Estimator "
                "primitive that accepts it."
            ) from exc
    return np.asarray(matrix, dtype=np.complex128)


def _constant_columns(values: _Float) -> NDArray[np.bool_]:
    """Columns that are identical for every sample, as when training with shared weights."""
    return np.asarray((values == values[:1]).all(axis=0), dtype=np.bool_)


class StatevectorCompiledCircuit(CompiledCircuit):
    """A circuit compiled for :class:`StatevectorEngine`.

    Use :meth:`StatevectorEngine.compile` to create one.

    Attributes
    ----------
    circuit : qiskit.QuantumCircuit
        The circuit as given.
    observable : qiskit.quantum_info.SparsePauliOp or tuple of SparsePauliOp
        The simplified observable with real coefficients (a tuple of them when compiled with
        a sequence of observables).
    observables : tuple of qiskit.quantum_info.SparsePauliOp
        The same as a tuple, a one-tuple for a single observable.
    num_qubits : int
        Number of qubits.
    """

    def __init__(
        self,
        circuit: Any,
        observable: Any,
        parameters: Sequence[Any] | None,
        *,
        max_qubits: int,
        max_batch_size: int | None,
        backend: str = "numpy",
        num_threads: int | None = None,
    ) -> None:
        analysis = analyze_circuit(circuit, parameters)
        n_qubits = analysis.num_qubits
        if n_qubits < 1:
            raise ValueError("the circuit must have at least one qubit.")
        if n_qubits > max_qubits:
            raise NotSupportedError(
                f"the circuit has {n_qubits} qubits, more than max_qubits={max_qubits} of "
                "StatevectorEngine (memory grows as 2**n_qubits). Pass a larger max_qubits, "
                "or use a PrimitiveEngine, e.g. with qiskit_aer.primitives.EstimatorV2."
            )
        checked, n_outputs = check_observables(observable, n_qubits)
        super().__init__(
            analysis.parameters,
            analysis.shift_counts,
            n_outputs,
            1 if n_outputs is None else count_measurement_bases(checked),
        )
        self.circuit = circuit
        self.observables = checked
        self.observable = checked[0] if n_outputs is None else checked
        self.num_qubits = n_qubits
        self._dim = 2**n_qubits
        if max_batch_size is None:
            cache_friendly = max(_MIN_CHUNK, _CACHE_AMPLITUDES // self._dim)
            self._chunk = max(1, min(cache_friendly, _AUTO_AMPLITUDES // self._dim))
        else:
            self._chunk = max_batch_size

        steps: list[_Step] = []
        for info in analysis.instructions:
            if info.kind == "no_op":
                continue
            if info.kind == "rotation":
                assert info.rotation is not None
                steps.append(_RotationStep(info.rotation, n_qubits))
            elif info.kind == "fixed":
                steps.append(_TensorStep(_fixed_matrix(info), info.qubits, n_qubits))
            else:
                raise NotSupportedError(self._unsupported_message(info))
        if n_qubits <= _DENSE_MAX_QUBITS:
            steps = _fuse(steps, self._dim)
        else:
            steps = _fuse_monomial(steps, n_qubits)

        # Fixed gates before the first rotation give the same state for every sample.
        first = next((i for i, s in enumerate(steps) if isinstance(s, _RotationStep)), len(steps))
        state: _Complex = np.zeros((1, self._dim), dtype=np.complex128)
        state[0, 0] = 1.0
        for step in steps[:first]:
            assert not isinstance(step, _RotationStep)
            state = step.apply(state, inverse=False)
        self._initial = state
        self._steps = steps[first:]
        self._operators = [o.to_matrix(sparse=True).tocsr() for o in checked]
        self._operator = self._operators[0]
        if backend not in ("numpy", "rust"):
            raise ValueError(f"backend must be 'numpy' or 'rust' here; got {backend!r}.")
        self._backend = backend
        self._num_threads = num_threads
        self._program: Any = self._make_program() if backend == "rust" else None

    @property
    def backend(self) -> str:
        """The simulation backend of this compiled circuit: ``"numpy"`` or ``"rust"``."""
        return self._backend

    def _make_program(self) -> Any:
        """Hand the compiled steps and observables to the Rust extension."""
        observables = [
            (
                np.asarray(op.indptr, dtype=np.int64),
                np.asarray(op.indices, dtype=np.int64),
                np.asarray(op.data, dtype=np.complex128),
            )
            for op in self._operators
        ]
        return load_rust().Program(
            self.num_qubits,
            np.ascontiguousarray(self._initial[0]),
            [_rust_step(step) for step in self._steps],
            observables,
            self._num_threads,
        )

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_program"] = None  # a Rust object cannot be pickled; it is rebuilt on load
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self._backend == "rust":
            if rust_problem() is None:
                self._program = self._make_program()
            else:  # unpickled where the extension is missing: same results, from NumPy
                self._backend = "numpy"

    def _position_array(self, position: dict[int, int]) -> NDArray[np.int64]:
        """Gradient index of each parameter column, or -1, for the Rust program."""
        out = np.full(self.num_parameters, -1, dtype=np.int64)
        for column, k in position.items():
            out[column] = k
        return out

    @property
    def supports_gradient(self) -> bool:
        """Always True: every compiled circuit supports adjoint gradients."""
        return True

    @staticmethod
    def _unsupported_message(info: InstructionInfo) -> str:
        if info.kind == "non_unitary":
            advice = (
                "StatevectorEngine simulates unitary circuits only (no mid-circuit measurement, "
                "reset or control flow). Remove it, or use a PrimitiveEngine with an Estimator "
                "primitive that accepts it."
            )
        else:
            names = ", ".join(ROTATION_GATES)
            advice = (
                f"StatevectorEngine supports fixed gates and the Pauli rotations {names} with "
                "angle a*p + b in a single parameter p. Decompose the gate, e.g. "
                "qiskit.transpile(circuit, basis_gates=['rx', 'ry', 'rz', 'cx']), or use a "
                "PrimitiveEngine (any Qiskit Estimator) with optimizer='spsa'."
            )
        return f"Unsupported {info.reason}. {advice}"

    # ------------------------------------------------------------------ simulation
    def _forward(
        self,
        values: _Float,
        constant: NDArray[np.bool_],
        state: _Complex | None = None,
        start: int = 0,
        stop: int | None = None,
    ) -> _Complex:
        """Run steps ``start:stop``; from the initial state, or from ``state`` (modified)."""
        if state is None:
            state = np.repeat(self._initial, values.shape[0], axis=0)
        for step in self._steps[start:stop]:
            if isinstance(step, _RotationStep):
                state = step.apply(state, step.angles(values, constant))
            else:
                state = step.apply(state, inverse=False)
        return state

    def _observe(self, state: _Complex, operator: Any = None) -> tuple[_Float, _Complex]:
        """Return expectation values and ``O state`` for ``operator`` (default: the single one)."""
        if operator is None:
            operator = self._operator
        applied = np.asarray(operator @ state.T, dtype=np.complex128).T
        # Re <psi|O psi> from the real and imaginary parts, without a conjugated copy.
        value = np.einsum("ij,ij->i", state.real, applied.real)
        value += np.einsum("ij,ij->i", state.imag, applied.imag)
        return value, applied

    def _observe_all(self, state: _Complex) -> _Float:
        """Return the expectation values of every observable of a sequence, shape (n, K)."""
        return np.stack([self._observe(state, op)[0] for op in self._operators], axis=1)

    def _batches(self, n: int) -> list[slice]:
        return [slice(i, min(i + self._chunk, n)) for i in range(0, n, self._chunk)]

    def _expectation(self, values: _Float) -> _Float:
        if self._program is not None:
            out = np.asarray(self._program.expectation(values), dtype=np.float64)
            return out if self.n_outputs is not None else out[:, 0]
        if self.n_outputs is not None:
            return np.concatenate(
                [
                    self._observe_all(self._forward(values[b], _constant_columns(values[b])))
                    for b in self._batches(len(values))
                ]
            )
        return np.concatenate(
            [
                self._observe(self._forward(values[b], _constant_columns(values[b])))[0]
                for b in self._batches(len(values))
            ]
        )

    def _value_and_gradient(self, values: _Float, wrt: tuple[int, ...]) -> tuple[_Float, _Float]:
        n = values.shape[0]
        position, needed = self._needed(wrt)
        if self._program is not None:
            value, gradient = self._program.value_and_gradient(
                values, self._position_array(position)
            )
            if self.n_outputs is not None:
                return value, gradient
            return value[:, 0], gradient[:, 0, :]
        if self.n_outputs is not None:
            k_out = self.n_outputs
            multi_value = np.empty((n, k_out), dtype=np.float64)
            multi_grad = np.zeros((n, k_out, len(wrt)), dtype=np.float64)
            for batch in self._batches(n):
                chunk = values[batch]
                constant = _constant_columns(chunk)
                state = self._forward(chunk, constant)
                for k, operator in enumerate(self._operators):
                    value, applied = self._observe(state, operator)
                    multi_value[batch, k] = value
                    multi_grad[batch, k] = self._backward(
                        chunk, constant, state, applied, needed, position, len(wrt)
                    )
            return multi_value, multi_grad
        out_value = np.empty(n, dtype=np.float64)
        out_grad = np.zeros((n, len(wrt)), dtype=np.float64)
        for batch in self._batches(n):
            value, gradient = self._adjoint(values[batch], needed, position, len(wrt))
            out_value[batch] = value
            out_grad[batch] = gradient
        return out_value, out_grad

    def _needed(self, wrt: tuple[int, ...]) -> tuple[dict[int, int], list[int]]:
        """Gradient column of each ``wrt`` parameter, and the steps that depend on one."""
        position = {column: k for k, column in enumerate(wrt)}
        needed = [
            i
            for i, step in enumerate(self._steps)
            if isinstance(step, _RotationStep) and step.column in position
        ]
        return position, needed

    def _can_collapse(
        self,
        values: _Float,
        position: dict[int, int],
        needed: list[int],
        constant: NDArray[np.bool_],
    ) -> bool:
        """Whether rows can be collapsed: only steps before the first trainable one see data."""
        if not needed:
            return False
        n = values.shape[0]
        if n < _COLLAPSE_ROWS_PER_AMPLITUDE * self._dim or n * self._dim > _AUTO_AMPLITUDES:
            return False
        if not all(constant[column] for column in position):
            return False
        return all(
            constant[step.column]
            for step in self._steps[needed[0] :]
            if isinstance(step, _RotationStep)
        )

    def _value_and_weighted_gradient(
        self,
        values: _Float,
        wrt: tuple[int, ...],
        row_weights: Callable[[_Float], ArrayLike],
    ) -> tuple[_Float, _Float]:
        """Weighted gradient by batch collapse when possible, else from the per-row Jacobian.

        With ``|phi_i>`` the state just before the first trainable rotation and ``U`` the rest of
        the circuit (the same for every row), ``sum_i c_i <phi_i|U^dag O U|phi_i> =
        Tr(O U rho U^dag)`` for ``rho = sum_i c_i |phi_i><phi_i|``. Writing
        ``rho = sum_k lambda_k |v_k><v_k|`` (at most ``2**n`` terms), the weighted gradient is
        ``sum_k lambda_k`` times the gradient for the single state ``v_k``.
        """
        position, needed = self._needed(wrt)
        constant = _constant_columns(values)
        multi = self.n_outputs is not None
        collapse = self._can_collapse(values, position, needed, constant)
        if multi:
            assert self.n_outputs is not None
            # Collapse is repeated per output while the per-row pass is shared: measured break-even
            # at about 4, 8 and 14 times 2**n rows for 1, 3 and 6 outputs, i.e. (K + 1) / 2.
            collapse = collapse and values.shape[0] >= (
                _COLLAPSE_ROWS_PER_AMPLITUDE * self._dim * (self.n_outputs + 1) / 2
            )
        if not collapse and not multi:
            return super()._value_and_weighted_gradient(values, wrt, row_weights)
        if not collapse:
            return self._weighted_gradient_per_row(values, position, needed, row_weights)

        n = values.shape[0]
        first = needed[0]
        if self._program is not None:
            split = np.asarray(self._program.states(values, first), dtype=np.complex128)
            out = self._expectation(values)
        else:
            split = np.empty((n, self._dim), dtype=np.complex128)
            out = np.empty(self._out_shape(n), dtype=np.float64)
            for b in self._batches(n):
                chunk = values[b]
                chunk_constant = _constant_columns(chunk)
                before = self._forward(chunk, chunk_constant, stop=first)
                split[b] = before
                after = self._forward(chunk, chunk_constant, before, first)
                out[b] = self._observe_all(after) if multi else self._observe(after)[0]
        weights = self._check_row_weights(row_weights, out)

        gradient = np.zeros(len(wrt), dtype=np.float64)
        if not multi:
            gradient += self._collapsed_gradient(
                split, weights, values[:1], needed, position, len(wrt), 0
            )
            return out, gradient
        # One collapse per output k: sum_i c_ik <phi_i| U^dag O_k U |phi_i>.
        for k in range(len(self._operators)):
            gradient += self._collapsed_gradient(
                split, weights[:, k], values[:1], needed, position, len(wrt), k
            )
        return out, gradient

    def _collapsed_gradient(
        self,
        split: _Complex,
        weights: _Float,
        one: _Float,
        needed: list[int],
        position: dict[int, int],
        num_columns: int,
        index: int,
    ) -> _Float:
        """Weighted gradient of observable ``index`` from the states ``split`` at the first gate."""
        n = split.shape[0]
        first = needed[0]
        # rho[a, b] = sum_i c_i phi_i[a] conj(phi_i[b]), accumulated in chunks.
        rho = np.zeros((self._dim, self._dim), dtype=np.complex128)
        for b in self._batches(n):
            rho += (split[b].T * weights[b]) @ split[b].conj()
        eigenvalues, eigenvectors = np.linalg.eigh(rho)
        scale = np.abs(eigenvalues).max()
        keep = np.abs(eigenvalues) > _COLLAPSE_EIGENVALUE_TOL * scale
        gradient = np.zeros(num_columns, dtype=np.float64)
        if scale == 0.0 or not keep.any():
            return gradient
        lam = eigenvalues[keep]
        vectors = np.ascontiguousarray(eigenvectors[:, keep].T)
        if self._program is not None:
            grad = self._program.adjoint_from_states(
                one, vectors, first, index, self._position_array(position)
            )
            return np.asarray(lam @ grad, dtype=np.float64)
        operator = self._operators[index]
        # Every column used from the first trainable step on is constant: one row stands for all.
        for b in self._batches(len(lam)):
            k = b.stop - b.start
            _, grad = self._adjoint(
                np.repeat(one, k, axis=0),
                needed,
                position,
                num_columns,
                vectors[b].copy(),
                first,
                operator,
            )
            gradient += lam[b] @ grad
        return gradient

    def _weighted_gradient_per_row(
        self,
        values: _Float,
        position: dict[int, int],
        needed: list[int],
        row_weights: Callable[[_Float], ArrayLike],
    ) -> tuple[_Float, _Float]:
        """Several observables: one adjoint pass per row with ``sum_k c_ik O_k`` as observable.

        The weights depend on the values, so the forward pass runs once to get the values and
        again inside the adjoint pass; the backward pass dominates, so this costs little.
        """
        out = self._expectation(values)
        weights = self._check_row_weights(row_weights, out)
        gradient = np.zeros(len(position), dtype=np.float64)
        if not needed:
            return out, gradient
        if self._program is not None:
            # Rows run in parallel and are summed in row order, whatever the thread count.
            _, total = self._program.value_and_weighted_gradient(
                values, self._position_array(position), np.ascontiguousarray(weights)
            )
            return out, np.asarray(total, dtype=np.float64)
        for batch in self._batches(values.shape[0]):
            _, grad = self._adjoint(
                values[batch], needed, position, len(position), combine=weights[batch]
            )
            gradient += grad.sum(axis=0)
        return out, gradient

    def _adjoint(
        self,
        values: _Float,
        needed: list[int],
        position: dict[int, int],
        num_columns: int,
        state: _Complex | None = None,
        start: int = 0,
        operator: Any = None,
        combine: _Float | None = None,
    ) -> tuple[_Float, _Float]:
        """Forward pass, then the adjoint pass for ``operator`` or ``sum_k combine[:, k] O_k``."""
        constant = _constant_columns(values)
        state = self._forward(values, constant, state, start)
        if combine is None:
            value, applied = self._observe(state, operator)
        else:
            value = np.zeros(0, dtype=np.float64)  # not needed by the caller
            applied = np.zeros_like(state)
            for k, op in enumerate(self._operators):
                applied += combine[:, k, None] * self._observe(state, op)[1]
        return value, self._backward(
            values, constant, state, applied, needed, position, num_columns
        )

    def _backward(
        self,
        values: _Float,
        constant: NDArray[np.bool_],
        state: _Complex,
        applied: _Complex,
        needed: list[int],
        position: dict[int, int],
        num_columns: int,
    ) -> _Float:
        """Adjoint pass from the final ``state`` and ``lambda = O state``; shape (n, columns)."""
        n = values.shape[0]
        gradient = np.zeros((n, num_columns), dtype=np.float64)
        if not needed:
            return gradient
        # Propagate psi and lambda = O psi backwards together, stacked on the batch axis.
        stacked: _Complex = np.concatenate([state, applied], axis=0)
        first = needed[0]
        needed_set = set(needed)
        for i in range(len(self._steps) - 1, first - 1, -1):
            step = self._steps[i]
            if i in needed_set:
                assert isinstance(step, _RotationStep)
                lam = stacked[n:]
                moved = step.pauli(stacked[:n])
                # d<O>/d(theta) = Im <lambda| P |psi> = sum(Re(l) Im(p) - Im(l) Re(p)) for
                # exp(-i theta/2 P).
                overlap = np.einsum("ij,ij->i", lam.real, moved.imag)
                overlap -= np.einsum("ij,ij->i", lam.imag, moved.real)
                gradient[:, position[step.column]] += step.slope * overlap
            if i == first:
                continue  # nothing earlier is needed: skip un-applying the first rotation
            if isinstance(step, _RotationStep):
                theta = step.angles(values, constant)
                if not isinstance(theta, float):
                    theta = np.concatenate([theta, theta])
                stacked = step.apply(stacked, -theta)
            else:
                stacked = step.apply(stacked, inverse=True)
        return gradient


class StatevectorEngine(ExpectationEngine):
    """Exact, noiseless, batched statevector simulator with adjoint gradients.

    This is the default engine when no Estimator primitive is given. It runs on NumPy, or on the
    optional Rust extension ``qascade-rust`` (``pip install qascade[rust]``) when that is
    installed; both give the same results to about 1e-12. It supports any gate
    without free parameters (via its matrix) and the Pauli rotations ``rx, ry, rz, p, rxx, ryy,
    rzz, rzx`` whose angle is ``a * p + b`` for a single parameter ``p``. A parameter may be
    shared by many gates. Observables are any Hermitian ``SparsePauliOp``. Qubit ordering
    follows Qiskit (qubit 0 is the least significant bit).

    Parameters
    ----------
    max_qubits : int, default=20
        Largest circuit accepted; memory grows as ``2**num_qubits`` per sample.
    max_batch_size : int or None, default=None
        Number of samples simulated at once. ``None`` chooses a size that keeps a chunk's
        state arrays cache-sized (about ``2**14`` amplitudes, at least 16 samples), which is
        several times faster than one large array, and never exceeds about 64 MiB per state
        array. Results agree to rounding error (about 1e-15) whatever this setting. Used by the
        NumPy backend only.
    backend : {"auto", "numpy", "rust"}, default="auto"
        ``"auto"`` uses Rust when ``qascade_rust`` can be imported and its interface version
        matches, else NumPy. The environment variable ``QASCADE_STATEVECTOR_BACKEND`` (``auto``,
        ``numpy`` or ``rust``) replaces ``"auto"``, e.g. to force NumPy in a test run. An explicit
        ``"numpy"`` or ``"rust"`` is never overridden. ``"rust"`` raises ``ImportError`` naming
        ``pip install qascade[rust]`` when the extension is missing: a missing optional
        dependency is an ``ImportError``, as in scikit-learn and pandas, and a bad value is a
        ``ValueError``. The backend of a compiled circuit is ``compiled.backend``.
    num_threads : int or None, default=None
        Threads the Rust backend uses over samples; ``None`` uses all cores. Ignored by NumPy.
        Results do not depend on it. The boosters' ``n_jobs`` runs several learners at once, each
        with its own Rust pool, so with ``n_jobs > 1`` set ``num_threads`` to about
        ``cores // n_jobs`` to avoid oversubscribing the machine.

    Examples
    --------
    >>> import numpy as np
    >>> from qiskit.circuit import Parameter, QuantumCircuit
    >>> from qiskit.quantum_info import SparsePauliOp
    >>> theta = Parameter("theta")
    >>> qc = QuantumCircuit(1)
    >>> _ = qc.ry(theta, 0)
    >>> compiled = StatevectorEngine().compile(qc, SparsePauliOp("Z"))
    >>> value, grad = compiled.value_and_gradient(np.array([[0.0], [np.pi / 2]]), wrt=[0])
    >>> bool(np.allclose(value, [1.0, 0.0]) and np.allclose(grad[:, 0], [0.0, -1.0]))
    True
    >>> compiled.usage.circuit_executions  # 2 samples * (1 + 2 shifted gates)
    6
    """

    def __init__(
        self,
        *,
        max_qubits: int = 20,
        max_batch_size: int | None = None,
        backend: str = "auto",
        num_threads: int | None = None,
    ) -> None:
        self.max_qubits = _positive_int(max_qubits, "max_qubits")
        self.max_batch_size = (
            None if max_batch_size is None else _positive_int(max_batch_size, "max_batch_size")
        )
        self.backend = check_backend(backend)
        self.num_threads = check_num_threads(num_threads)
        if self.backend == "rust":
            resolve_backend("rust")  # fail here, not at the first compile

    @property
    def exact(self) -> bool:
        """Always True: results carry no sampling or device noise.

        Examples
        --------
        >>> StatevectorEngine().exact
        True
        """
        return True

    def compile(
        self,
        circuit: Any,
        observable: Any,
        parameters: Sequence[Any] | None = None,
    ) -> StatevectorCompiledCircuit:
        """Prepare a circuit and an observable for repeated evaluation.

        Parameters
        ----------
        circuit : qiskit.QuantumCircuit
            The parameterised circuit, acting on the all-zero state. Barriers and delays are
            ignored and the global phase is irrelevant.
        observable : SparsePauliOp or list/tuple of SparsePauliOp
            A Hermitian observable on the same number of qubits, or a non-empty list or tuple
            of them (results then carry an output axis; see :class:`CompiledCircuit`).
        parameters : sequence of qiskit.circuit.Parameter, optional
            Column order of the ``values`` arrays. Must contain every circuit parameter;
            extra parameters are allowed and get zero gradient. Defaults to
            ``tuple(circuit.parameters)``.

        Returns
        -------
        StatevectorCompiledCircuit
            The compiled object.

        Raises
        ------
        NotSupportedError
            For measurements, resets, control flow, parameterised gates other than the
            supported rotations, angles that are not affine in one parameter, instructions
            without a unitary matrix, or more than ``max_qubits`` qubits.
        TypeError, ValueError
            For invalid circuits, observables or parameter lists.

        Examples
        --------
        >>> import numpy as np
        >>> from qiskit.circuit import Parameter, QuantumCircuit
        >>> from qiskit.quantum_info import SparsePauliOp
        >>> a = Parameter('a')
        >>> qc = QuantumCircuit(2)
        >>> _ = qc.ry(a, 0)
        >>> _ = qc.cx(0, 1)
        >>> compiled = StatevectorEngine().compile(qc, SparsePauliOp('IZ'))
        >>> compiled.expectation(np.array([[np.pi / 3]])).round(6).tolist()
        [0.5]
        >>> compiled.num_qubits, compiled.num_parameters
        (2, 1)
        """
        return StatevectorCompiledCircuit(
            circuit,
            observable,
            parameters,
            max_qubits=self.max_qubits,
            max_batch_size=self.max_batch_size,
            backend=self.resolved_backend,
            num_threads=self.num_threads,
        )

    @property
    def resolved_backend(self) -> str:
        """``"numpy"`` or ``"rust"``: what ``backend`` (and the environment) select right now.

        Examples
        --------
        >>> StatevectorEngine(backend='numpy').resolved_backend
        'numpy'
        """
        return resolve_backend(self.backend)

    def __repr__(self) -> str:
        shown = f"backend={self.backend!r}"
        if self.backend == "auto":
            shown += f", using={self.resolved_backend!r}"
        if self.num_threads is not None:
            shown += f", num_threads={self.num_threads}"
        return (
            f"StatevectorEngine(max_qubits={self.max_qubits}, "
            f"max_batch_size={self.max_batch_size}, {shown})"
        )
