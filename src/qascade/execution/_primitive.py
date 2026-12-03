"""Execution through any Qiskit ``BaseEstimatorV2`` primitive, with batched parameter shift."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import Parameter, ParameterExpression, ParameterVector, QuantumCircuit
from qiskit.primitives import BaseEstimatorV2, StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp

from qascade._typing import PassManagerLike
from qascade.execution._analysis import (
    ROTATION_GATES,
    CircuitAnalysis,
    analyze_circuit,
    check_observable,
)
from qascade.execution._base import CompiledCircuit, ExpectationEngine, _positive_int

__all__ = ["PrimitiveCompiledCircuit", "PrimitiveEngine"]

_Float = NDArray[np.float64]
_SHIFT = 0.5 * math.pi
#: Name of the internal parameter vector, one element per rotation occurrence.
INTERNAL_PREFIX = "_qascade_theta"


def _rewrite(circuit: Any, analysis: CircuitAnalysis) -> tuple[Any, Any]:
    """Give every rotation occurrence its own internal parameter.

    Returns the rewritten circuit and the internal ``ParameterVector``. Instructions that are
    not parameter-dependent rotations are copied unchanged (rotations with a constant angle
    are bound). A symbolic global phase is dropped; it does not affect expectation values.
    """
    rotations = analysis.rotations
    theta = ParameterVector(INTERNAL_PREFIX, len(rotations))
    rewritten = circuit.copy_empty_like()
    if isinstance(rewritten.global_phase, ParameterExpression):
        rewritten.global_phase = 0.0
    k = 0
    for info, instruction in zip(analysis.instructions, circuit.data, strict=True):
        if info.rotation is not None:
            gate_class = ROTATION_GATES[info.name][0]
            rewritten.append(gate_class(theta[k]), instruction.qubits, instruction.clbits)
            k += 1
        else:
            rewritten.append(info.operation, instruction.qubits, instruction.clbits)
    return rewritten, theta


class PrimitiveCompiledCircuit(CompiledCircuit):
    """A circuit compiled for :class:`PrimitiveEngine`.

    Use :meth:`PrimitiveEngine.compile` to create one.

    Attributes
    ----------
    circuit : qiskit.QuantumCircuit
        The circuit as given.
    observable : qiskit.quantum_info.SparsePauliOp
        The simplified observable with real coefficients, on the circuit's qubits.
    isa_circuit : qiskit.QuantumCircuit
        The circuit actually sent to the estimator: when gradients are supported this is the
        rewritten circuit (one internal parameter per rotation occurrence), transpiled by the
        pass manager if one was given.
    isa_observable : qiskit.quantum_info.SparsePauliOp
        The observable with the transpiled layout applied.
    """

    def __init__(
        self,
        engine: PrimitiveEngine,
        circuit: QuantumCircuit,
        observable: SparsePauliOp,
        parameters: Sequence[Parameter] | None,
    ) -> None:
        analysis = analyze_circuit(circuit, parameters)
        super().__init__(analysis.parameters, analysis.shift_counts)
        self._engine = engine
        self.circuit = circuit
        self.observable = check_observable(observable, analysis.num_qubits)
        blocker = analysis.gradient_blocker
        self._gradient_reason: str | None = None if blocker is None else blocker.reason

        rotations = analysis.rotations
        self._columns = np.array([r.parameter_index for r in rotations], dtype=np.intp)
        self._slopes = np.array([r.coefficient for r in rotations], dtype=np.float64)
        self._offsets = np.array([r.offset for r in rotations], dtype=np.float64)

        if blocker is None:
            target, theta = _rewrite(circuit, analysis)
            source_names = {element.name: k for k, element in enumerate(theta)}
        else:
            target = circuit
            source_names = {p.name: j for j, p in enumerate(self.parameters)}

        pass_manager = engine.pass_manager
        if pass_manager is None:
            isa = target
            isa_observable = self.observable
        else:
            isa = pass_manager.run(target)
            if isa.layout is not None:
                isa_observable = self.observable.apply_layout(isa.layout)
            else:
                isa_observable = self.observable.apply_layout(None, isa.num_qubits)
        self.isa_circuit = isa
        self.isa_observable = isa_observable

        # Bind by name: transpilation may reorder or drop parameters.
        isa_columns: list[int] = []
        for parameter in isa.parameters:
            if parameter.name not in source_names:
                raise ValueError(
                    f"the transpiled circuit has a parameter '{parameter.name}' that is not in "
                    "the input circuit; the pass manager must not introduce new parameters."
                )
            isa_columns.append(source_names[parameter.name])
        self._isa_columns = np.array(isa_columns, dtype=np.intp)

    @property
    def supports_gradient(self) -> bool:
        """Whether every parameter-dependent gate is a shift-compatible Pauli rotation."""
        return self._gradient_reason is None

    def _gradient_unsupported_message(self) -> str:
        names = ", ".join(ROTATION_GATES)
        return (
            f"Parameter-shift gradients are not available: {self._gradient_reason}. Use "
            "optimizer='spsa' (gradient-free), or decompose the gate into fixed gates and the "
            f"Pauli rotations {names} with angles a*p + b in a single parameter, e.g. "
            "qiskit.transpile(circuit, basis_gates=['rx', 'ry', 'rz', 'cx'])."
        )

    def _internal(self, values: _Float) -> _Float:
        """Map user values (n, P) to internal per-occurrence angles (n, R)."""
        return values[:, self._columns] * self._slopes + self._offsets

    def _source(self, values: _Float) -> _Float:
        return self._internal(values) if self.supports_gradient else values

    def _run(self, source_rows: _Float) -> _Float:
        """Evaluate the expectation for each row of source values, chunked into PUBs."""
        rows = source_rows[:, self._isa_columns]
        total = rows.shape[0]
        chunk = self._engine.max_batch_size or total
        options: dict[str, Any] = {}
        if self._engine.precision is not None:
            options["precision"] = self._engine.precision
        estimator = self._engine.estimator
        jobs = []
        sizes = []
        for start in range(0, total, chunk):
            block = rows[start : start + chunk]
            if block.shape[1] == 0:
                # Some primitives mishandle empty bindings; broadcast the observable instead.
                pub: tuple[Any, ...] = (self.isa_circuit, [self.isa_observable] * len(block))
            else:
                pub = (self.isa_circuit, self.isa_observable, block)
            jobs.append(estimator.run([pub], **options))
            sizes.append(len(block))
        results = []
        for job, size in zip(jobs, sizes, strict=True):
            evs = np.asarray(job.result()[0].data.evs, dtype=np.float64).reshape(-1)
            if evs.shape[0] != size:
                raise RuntimeError(
                    f"the estimator returned {evs.shape[0]} expectation values for a PUB of "
                    f"{size} parameter sets."
                )
            results.append(evs)
        return np.concatenate(results)

    def _expectation(self, values: _Float) -> _Float:
        return self._run(self._source(values))

    def _value_and_gradient(self, values: _Float, wrt: tuple[int, ...]) -> tuple[_Float, _Float]:
        n = values.shape[0]
        internal = self._internal(values)
        position = {column: k for k, column in enumerate(wrt)}
        shifted = np.array(
            [g for g, column in enumerate(self._columns) if int(column) in position],
            dtype=np.intp,
        )
        num_shifted = shifted.shape[0]
        # Row 0: unshifted; rows 1 + 2k and 2 + 2k: occurrence shifted[k] at +pi/2 and -pi/2.
        sets = np.repeat(internal[:, None, :], 1 + 2 * num_shifted, axis=1)
        k = np.arange(num_shifted)
        sets[:, 1 + 2 * k, shifted] += _SHIFT
        sets[:, 2 + 2 * k, shifted] -= _SHIFT
        flat = sets.reshape(n * (1 + 2 * num_shifted), internal.shape[1])
        evs = self._run(flat).reshape(n, 1 + 2 * num_shifted)
        derivative = 0.5 * (evs[:, 1::2] - evs[:, 2::2])
        # Chain rule: d<O>/dp_j = sum over occurrences g of p_j of a_g * d<O>/d(theta_g).
        chain = np.zeros((num_shifted, len(wrt)), dtype=np.float64)
        for row, g in enumerate(shifted):
            chain[row, position[int(self._columns[g])]] = self._slopes[g]
        return evs[:, 0], derivative @ chain


class PrimitiveEngine(ExpectationEngine):
    """Evaluate circuits with any Qiskit ``BaseEstimatorV2`` primitive.

    Expectation values work for any circuit the estimator accepts. Gradients use the
    parameter-shift rule and need every parameter-dependent gate to be one of ``rx, ry, rz, p,
    rxx, ryy, rzz, rzx`` with angle ``a * p + b`` in a single parameter; parameters shared by
    several gates are handled by shifting each occurrence separately. All shifted parameter sets
    of a batch are packed into broadcast PUBs.

    Parameters
    ----------
    estimator : qiskit.primitives.BaseEstimatorV2
        The primitive, e.g. ``qiskit.primitives.StatevectorEstimator()``, an Aer
        ``EstimatorV2`` or an IBM Runtime estimator.
    pass_manager : object with a ``run(circuit)`` method, optional
        Applied once per compiled circuit, e.g. from
        ``qiskit.transpiler.generate_preset_pass_manager``. The observable is mapped through
        the resulting layout. Required for hardware backends that only accept ISA circuits.
    precision : float, optional
        Target precision passed as the run-level ``precision=`` argument of
        ``estimator.run``. ``None`` uses the estimator's default.
    max_batch_size : int, optional
        Largest number of parameter sets per PUB; each PUB is sent as its own job. ``None``
        sends everything in one PUB.

    Examples
    --------
    >>> import numpy as np
    >>> from qiskit.circuit import Parameter, QuantumCircuit
    >>> from qiskit.primitives import StatevectorEstimator
    >>> from qiskit.quantum_info import SparsePauliOp
    >>> theta = Parameter("theta")
    >>> qc = QuantumCircuit(1)
    >>> _ = qc.ry(theta, 0)
    >>> engine = PrimitiveEngine(StatevectorEstimator())
    >>> compiled = engine.compile(qc, SparsePauliOp("Z"))
    >>> value, grad = compiled.value_and_gradient(np.array([[np.pi / 3]]), wrt=[0])
    >>> bool(np.allclose([value[0], grad[0, 0]], [0.5, -np.sqrt(3) / 2]))
    True
    """

    def __init__(
        self,
        estimator: BaseEstimatorV2,
        *,
        pass_manager: PassManagerLike | None = None,
        precision: float | None = None,
        max_batch_size: int | None = None,
    ) -> None:
        if not isinstance(estimator, BaseEstimatorV2):
            raise TypeError(
                "estimator must be a qiskit.primitives.BaseEstimatorV2 (an Estimator V2 "
                f"primitive); got {type(estimator).__name__}."
            )
        if pass_manager is not None and not callable(getattr(pass_manager, "run", None)):
            raise TypeError(
                "pass_manager must have a run(circuit) method, e.g. the result of "
                "qiskit.transpiler.generate_preset_pass_manager."
            )
        if precision is not None:
            if isinstance(precision, bool) or not isinstance(precision, (int, float)):
                raise TypeError(f"precision must be a float or None; got {precision!r}.")
            precision = float(precision)
            if not (math.isfinite(precision) and precision >= 0.0):
                raise ValueError(f"precision must be a finite number >= 0; got {precision}.")
        self.estimator = estimator
        self.pass_manager = pass_manager
        self.precision = precision
        self.max_batch_size = (
            None if max_batch_size is None else _positive_int(max_batch_size, "max_batch_size")
        )

    @property
    def exact(self) -> bool:
        """True only for a ``StatevectorEstimator`` running at zero precision."""
        if not isinstance(self.estimator, StatevectorEstimator):
            return False
        precision = self.precision
        if precision is None:
            precision = float(self.estimator.default_precision)
        return precision == 0.0

    def compile(
        self,
        circuit: QuantumCircuit,
        observable: SparsePauliOp,
        parameters: Sequence[Parameter] | None = None,
    ) -> PrimitiveCompiledCircuit:
        """Prepare a circuit and an observable for repeated evaluation.

        Parameters
        ----------
        circuit : qiskit.QuantumCircuit
            The circuit. Any circuit the estimator accepts can be evaluated; gradients need
            shift-compatible gates (see :attr:`CompiledCircuit.supports_gradient`).
        observable : qiskit.quantum_info.SparsePauliOp
            A Hermitian observable on the circuit's (virtual) qubits.
        parameters : sequence of qiskit.circuit.Parameter, optional
            Column order of the ``values`` arrays. Must contain every circuit parameter;
            extra parameters are allowed and get zero gradient. Defaults to
            ``tuple(circuit.parameters)``.

        Returns
        -------
        PrimitiveCompiledCircuit
            The compiled object, holding the transpiled circuit.

        Raises
        ------
        TypeError, ValueError
            For invalid circuits, observables or parameter lists, or a pass manager that
            introduces parameters.
        """
        return PrimitiveCompiledCircuit(self, circuit, observable, parameters)

    def __repr__(self) -> str:
        return (
            f"PrimitiveEngine({type(self.estimator).__name__}, "
            f"pass_manager={self.pass_manager!r}, precision={self.precision}, "
            f"max_batch_size={self.max_batch_size})"
        )
