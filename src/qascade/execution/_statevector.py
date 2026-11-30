"""Built-in batched NumPy statevector simulator with adjoint gradients."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from qiskit.quantum_info import Operator

from qascade.exceptions import NotSupportedError
from qascade.execution._analysis import (
    ROTATION_GATES,
    InstructionInfo,
    Rotation,
    analyze_circuit,
    check_observable,
)
from qascade.execution._base import CompiledCircuit, ExpectationEngine, _positive_int

__all__ = ["StatevectorCompiledCircuit", "StatevectorEngine"]

#: Amplitudes per state array when ``max_batch_size`` is None: 2**22 complex128 numbers are
#: 64 MiB; the backward pass holds a stacked array twice that size.
_AUTO_AMPLITUDES = 2**22

_Complex = NDArray[np.complex128]
_Float = NDArray[np.float64]


#: Up to this many qubits, runs of consecutive fixed gates are fused into one dense matrix.
_DENSE_MAX_QUBITS = 6


class _TensorStep:
    """A fixed k-qubit unitary applied by tensor contraction to states of shape (B, 2**N)."""

    __slots__ = ("adjoint", "axes", "num_axes", "shape", "tensor")

    def __init__(self, matrix: _Complex, qubits: tuple[int, ...], num_qubits: int) -> None:
        k = len(qubits)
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

    def angles(self, values: _Float) -> _Float:
        return self.slope * values[:, self.column] + self.offset

    def pauli(self, state: _Complex) -> _Complex:
        if self.perm is not None:
            return self.factor * state[:, self.perm]
        return self.factor * state

    def apply(self, state: _Complex, theta: _Float) -> _Complex:
        half = 0.5 * theta[:, None]
        c = np.cos(half)
        s = np.sin(half)
        if self.perm is not None:
            return c * state + s * (self.minus_i_factor * state[:, self.perm])
        # Diagonal Pauli: a single phase multiplication, exp(-i theta/2 * (+-1)).
        return state * (c + s * self.minus_i_factor)


_Step = _TensorStep | _DenseStep | _RotationStep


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


class StatevectorCompiledCircuit(CompiledCircuit):
    """A circuit compiled for :class:`StatevectorEngine`.

    Use :meth:`StatevectorEngine.compile` to create one.

    Attributes
    ----------
    circuit : qiskit.QuantumCircuit
        The circuit as given.
    observable : qiskit.quantum_info.SparsePauliOp
        The simplified observable with real coefficients.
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
    ) -> None:
        analysis = analyze_circuit(circuit, parameters)
        super().__init__(analysis.parameters, analysis.shift_counts)
        n_qubits = analysis.num_qubits
        if n_qubits < 1:
            raise ValueError("the circuit must have at least one qubit.")
        if n_qubits > max_qubits:
            raise NotSupportedError(
                f"the circuit has {n_qubits} qubits, more than max_qubits={max_qubits} of "
                "StatevectorEngine (memory grows as 2**n_qubits). Pass a larger max_qubits, "
                "or use a PrimitiveEngine, e.g. with qiskit_aer.primitives.EstimatorV2."
            )
        self.circuit = circuit
        self.observable = check_observable(observable, n_qubits)
        self.num_qubits = n_qubits
        self._dim = 2**n_qubits
        if max_batch_size is None:
            self._chunk = max(1, _AUTO_AMPLITUDES // self._dim)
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

        # Fixed gates before the first rotation give the same state for every sample.
        first = next((i for i, s in enumerate(steps) if isinstance(s, _RotationStep)), len(steps))
        state: _Complex = np.zeros((1, self._dim), dtype=np.complex128)
        state[0, 0] = 1.0
        for step in steps[:first]:
            assert not isinstance(step, _RotationStep)
            state = step.apply(state, inverse=False)
        self._initial = state
        self._steps = steps[first:]
        self._operator = self.observable.to_matrix(sparse=True).tocsr()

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
    def _forward(self, values: _Float) -> _Complex:
        state: _Complex = np.repeat(self._initial, values.shape[0], axis=0)
        for step in self._steps:
            if isinstance(step, _RotationStep):
                state = step.apply(state, step.angles(values))
            else:
                state = step.apply(state, inverse=False)
        return state

    def _observe(self, state: _Complex) -> tuple[_Float, _Complex]:
        applied = np.asarray(self._operator @ state.T, dtype=np.complex128).T
        value = np.einsum("ij,ij->i", state.conj(), applied).real
        return np.asarray(value, dtype=np.float64), applied

    def _batches(self, n: int) -> list[slice]:
        return [slice(i, min(i + self._chunk, n)) for i in range(0, n, self._chunk)]

    def _expectation(self, values: _Float) -> _Float:
        return np.concatenate(
            [self._observe(self._forward(values[b]))[0] for b in self._batches(len(values))]
        )

    def _value_and_gradient(self, values: _Float, wrt: tuple[int, ...]) -> tuple[_Float, _Float]:
        n = values.shape[0]
        out_value = np.empty(n, dtype=np.float64)
        out_grad = np.zeros((n, len(wrt)), dtype=np.float64)
        position = {column: k for k, column in enumerate(wrt)}
        needed = [
            i
            for i, step in enumerate(self._steps)
            if isinstance(step, _RotationStep) and step.column in position
        ]
        for batch in self._batches(n):
            value, gradient = self._adjoint(values[batch], needed, position, len(wrt))
            out_value[batch] = value
            out_grad[batch] = gradient
        return out_value, out_grad

    def _adjoint(
        self,
        values: _Float,
        needed: list[int],
        position: dict[int, int],
        num_columns: int,
    ) -> tuple[_Float, _Float]:
        n = values.shape[0]
        state = self._forward(values)
        value, applied = self._observe(state)
        gradient = np.zeros((n, num_columns), dtype=np.float64)
        if not needed:
            return value, gradient
        # Propagate psi and lambda = O psi backwards together, stacked on the batch axis.
        stacked: _Complex = np.concatenate([state, applied], axis=0)
        doubled = np.concatenate([values, values], axis=0)
        first = needed[0]
        needed_set = set(needed)
        for i in range(len(self._steps) - 1, first - 1, -1):
            step = self._steps[i]
            if i in needed_set:
                assert isinstance(step, _RotationStep)
                psi = stacked[:n]
                lam = stacked[n:]
                overlap = np.einsum("ij,ij->i", lam.conj(), step.pauli(psi))
                # d<O>/d(theta) = Im <lambda| P |psi> for exp(-i theta/2 P).
                gradient[:, position[step.column]] += step.slope * overlap.imag
            if i == first:
                continue  # nothing earlier is needed: skip un-applying the first rotation
            if isinstance(step, _RotationStep):
                stacked = step.apply(stacked, -step.angles(doubled))
            else:
                stacked = step.apply(stacked, inverse=True)
        return value, gradient


class StatevectorEngine(ExpectationEngine):
    """Exact, noiseless, batched NumPy statevector simulator with adjoint gradients.

    This is the default engine when no Estimator primitive is given. It supports any gate
    without free parameters (via its matrix) and the Pauli rotations ``rx, ry, rz, p, rxx, ryy,
    rzz, rzx`` whose angle is ``a * p + b`` for a single parameter ``p``. A parameter may be
    shared by many gates. Observables are any Hermitian ``SparsePauliOp``. Qubit ordering
    follows Qiskit (qubit 0 is the least significant bit).

    Parameters
    ----------
    max_qubits : int, default=20
        Largest circuit accepted; memory grows as ``2**num_qubits`` per sample.
    max_batch_size : int or None, default=None
        Number of samples simulated at once. ``None`` chooses a size that keeps each state
        array below about 64 MiB. Results do not depend on this setting.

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

    def __init__(self, *, max_qubits: int = 20, max_batch_size: int | None = None) -> None:
        self.max_qubits = _positive_int(max_qubits, "max_qubits")
        self.max_batch_size = (
            None if max_batch_size is None else _positive_int(max_batch_size, "max_batch_size")
        )

    @property
    def exact(self) -> bool:
        """Always True: results carry no sampling or device noise."""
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
        observable : qiskit.quantum_info.SparsePauliOp
            A Hermitian observable on the same number of qubits.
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
        """
        return StatevectorCompiledCircuit(
            circuit,
            observable,
            parameters,
            max_qubits=self.max_qubits,
            max_batch_size=self.max_batch_size,
        )

    def __repr__(self) -> str:
        return (
            f"StatevectorEngine(max_qubits={self.max_qubits}, max_batch_size={self.max_batch_size})"
        )
