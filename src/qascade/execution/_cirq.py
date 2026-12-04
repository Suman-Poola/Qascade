"""Execution through Cirq simulators, with batched parameter shift."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from qascade.execution._base import ExpectationEngine, _positive_int
from qascade.execution._flat import FlatCircuit, _FlatCompiledCircuit, observable_terms

__all__ = ["CirqCompiledCircuit", "CirqEngine"]

_Float = NDArray[np.float64]


def _import_cirq() -> Any:
    try:
        import cirq
    except ImportError as exc:
        raise ImportError(
            "CirqEngine needs Cirq; install it with `pip install qascade[cirq]` "
            "(or `pip install cirq-core`)."
        ) from exc
    return cirq


def _to_cirq_circuit(cirq: Any, flat: FlatCircuit, qubits: list[Any], symbols: list[Any]) -> Any:
    """Build the ``cirq.Circuit`` of a flat circuit; internal parameter ``k`` is ``symbols[k]``."""
    import sympy

    fixed = {
        "h": cirq.H,
        "x": cirq.X,
        "y": cirq.Y,
        "z": cirq.Z,
        "s": cirq.S,
        "sdg": cirq.S**-1,
        "t": cirq.T,
        "tdg": cirq.T**-1,
        "sx": cirq.X**0.5,
        "sxdg": cirq.X**-0.5,
        "cx": cirq.CNOT,
        "cy": cirq.Y.controlled(),
        "cz": cirq.CZ,
        "swap": cirq.SWAP,
        "ccx": cirq.CCX,
    }
    pair_gates = {"rxx": cirq.XXPowGate, "ryy": cirq.YYPowGate, "rzz": cirq.ZZPowGate}
    single_gates = {"rx": cirq.rx, "ry": cirq.ry, "rz": cirq.rz}

    ops: list[Any] = []
    for op in flat.operations:
        targets = [qubits[q] for q in op.qubits]
        if op.name in fixed:
            ops.append(fixed[op.name].on(*targets))
            continue
        angle = symbols[op.parameter] if op.parameter is not None else op.angle
        if op.name in single_gates:
            ops.append(single_gates[op.name](angle).on(*targets))
        elif op.name in pair_gates:
            # exp(-i theta/2 P P) is PowGate(exponent=theta/pi) with global_shift=-1/2.
            gate = pair_gates[op.name](exponent=angle / sympy.pi, global_shift=-0.5)
            ops.append(gate.on(*targets))
        else:  # rzx: Z on the first qubit, X on the second
            ops.append(cirq.H.on(targets[1]))
            ops.append(cirq.ZZPowGate(exponent=angle / sympy.pi, global_shift=-0.5).on(*targets))
            ops.append(cirq.H.on(targets[1]))
    return cirq.Circuit(ops)


def _to_cirq_observable(cirq: Any, observable: SparsePauliOp, qubits: list[Any]) -> Any:
    """Convert a Qiskit Pauli operator (little-endian labels) to a ``cirq.PauliSum``."""
    paulis = {"X": cirq.X, "Y": cirq.Y, "Z": cirq.Z}
    strings = [
        cirq.PauliString({qubits[q]: paulis[ch] for q, ch in word}, coefficient=coeff)
        for coeff, word in observable_terms(observable)
    ]
    return cirq.PauliSum.from_pauli_strings(strings)


class CirqCompiledCircuit(_FlatCompiledCircuit):
    """A circuit compiled for :class:`CirqEngine`.

    Use :meth:`CirqEngine.compile` to create one. Besides the attributes of the shared base
    (``circuit``, ``observable``, ``observables``, ``flat``) it holds ``cirq_circuit``, the
    ``cirq.Circuit`` on ``cirq.LineQubit`` s with one ``sympy`` symbol per internal parameter.
    """

    def __init__(
        self,
        engine: CirqEngine,
        circuit: QuantumCircuit,
        observable: SparsePauliOp | Sequence[SparsePauliOp],
        parameters: Sequence[Parameter] | None,
    ) -> None:
        cirq = _import_cirq()
        import sympy

        super().__init__(engine.max_batch_size, circuit, observable, parameters)
        self._engine = engine
        self._qubits = cirq.LineQubit.range(self.flat.num_qubits)
        self._names = [f"_qascade_theta_{k}" for k in range(self.flat.num_parameters)]
        symbols = [sympy.Symbol(name) for name in self._names]
        self.cirq_circuit = _to_cirq_circuit(cirq, self.flat, self._qubits, symbols)
        self._cirq_observables = [
            _to_cirq_observable(cirq, o, self._qubits) for o in self.observables
        ]

    def _evaluate(self, block: _Float) -> _Float:
        sweep = [dict(zip(self._names, map(float, row), strict=True)) for row in block]
        results = self._engine.simulator.simulate_expectation_values_sweep(
            self.cirq_circuit,
            self._cirq_observables,
            sweep,
            qubit_order=self._qubits,
        )
        return np.asarray(np.real(np.asarray(results)), dtype=np.float64)


class CirqEngine(ExpectationEngine):
    """Evaluate circuits with a Cirq simulator, with batched parameter shift.

    The Qiskit circuit is converted at the engine boundary to a ``cirq.Circuit`` on
    ``cirq.LineQubit`` s (qubit ``q`` of the circuit is ``LineQubit(q)``), with one ``sympy``
    symbol per rotation occurrence, and the observables become ``cirq.PauliSum`` objects
    (Qiskit's little-endian Pauli labels are mapped to the right qubits). Each batch is
    evaluated with ``simulate_expectation_values_sweep``. Gradients use the parameter-shift
    rule exactly as :class:`PrimitiveEngine` does, so they need the same gates: fixed gates
    ``h x y z s sdg t tdg sx sxdg cx cy cz swap ccx`` and the Pauli rotations ``rx, ry, rz, p,
    rxx, ryy, rzz, rzx`` with angle ``a * p + b`` in a single parameter. Anything else raises
    :class:`~qascade.exceptions.NotSupportedError` when compiling.

    Parameters
    ----------
    simulator : cirq.SimulatesExpectationValues, optional
        The simulator: ``cirq.Simulator(dtype=numpy.complex128)`` (the default, double
        precision; Cirq's own default is single precision) or, for example,
        ``qsimcirq.QSimSimulator()``.
    max_batch_size : int, optional
        Largest number of parameter sets per ``simulate_expectation_values_sweep`` call.
        ``None`` sends everything in one call.

    Examples
    --------
    >>> import numpy as np
    >>> from qiskit.circuit import Parameter, QuantumCircuit
    >>> from qiskit.quantum_info import SparsePauliOp
    >>> theta = Parameter("theta")
    >>> qc = QuantumCircuit(1)
    >>> _ = qc.ry(theta, 0)
    >>> compiled = CirqEngine().compile(qc, SparsePauliOp("Z"))
    >>> value, grad = compiled.value_and_gradient(np.array([[np.pi / 3]]), wrt=[0])
    >>> bool(np.allclose([value[0], grad[0, 0]], [0.5, -np.sqrt(3) / 2]))
    True
    """

    def __init__(self, simulator: Any = None, *, max_batch_size: int | None = None) -> None:
        cirq = _import_cirq()
        if simulator is None:
            simulator = cirq.Simulator(dtype=np.complex128)
        if not isinstance(simulator, cirq.SimulatesExpectationValues):
            raise TypeError(
                "simulator must be a cirq.SimulatesExpectationValues (for example "
                f"cirq.Simulator() or qsimcirq.QSimSimulator()); got {type(simulator).__name__}."
            )
        self.simulator = simulator
        self.max_batch_size = (
            None if max_batch_size is None else _positive_int(max_batch_size, "max_batch_size")
        )

    @property
    def exact(self) -> bool:
        """True unless the simulator was given a noise model (noisy runs are sampled).

        Examples
        --------
        >>> CirqEngine().exact  # doctest: +SKIP
        True
        """
        cirq = _import_cirq()
        noise = getattr(self.simulator, "noise", None)
        return noise is None or noise is cirq.NO_NOISE or type(noise).__name__ == "_NoNoiseModel"

    def compile(
        self,
        circuit: QuantumCircuit,
        observable: SparsePauliOp | Sequence[SparsePauliOp],
        parameters: Sequence[Parameter] | None = None,
    ) -> CirqCompiledCircuit:
        """Convert a circuit and observable(s) to Cirq for repeated evaluation.

        Parameters
        ----------
        circuit : qiskit.QuantumCircuit
            The circuit, acting on the all-zero state.
        observable : SparsePauliOp or list/tuple of SparsePauliOp
            A Hermitian observable on the circuit's qubits, or a non-empty sequence of them.
        parameters : sequence of qiskit.circuit.Parameter, optional
            Column order of the ``values`` arrays; defaults to ``tuple(circuit.parameters)``.

        Returns
        -------
        CirqCompiledCircuit
            The compiled object.

        Raises
        ------
        NotSupportedError
            If the circuit has a gate that cannot be converted.

        Examples
        --------
        >>> import numpy as np
        >>> from qiskit.circuit import Parameter, QuantumCircuit
        >>> from qiskit.quantum_info import SparsePauliOp
        >>> qc = QuantumCircuit(1)
        >>> _ = qc.ry(Parameter('theta'), 0)
        >>> compiled = CirqEngine().compile(qc, SparsePauliOp('Z'))  # doctest: +SKIP
        >>> compiled.expectation(np.array([[np.pi / 3]])).round(6).tolist()  # doctest: +SKIP
        [0.5]
        """
        return CirqCompiledCircuit(self, circuit, observable, parameters)

    def __repr__(self) -> str:
        return f"CirqEngine({type(self.simulator).__name__}, max_batch_size={self.max_batch_size})"
