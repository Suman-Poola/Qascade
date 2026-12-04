"""Execution through PennyLane devices, with batched parameter shift."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from qascade.execution._base import ExpectationEngine, _positive_int
from qascade.execution._flat import FlatCircuit, _FlatCompiledCircuit, observable_terms

__all__ = ["PennyLaneCompiledCircuit", "PennyLaneEngine"]

_Float = NDArray[np.float64]


def _import_pennylane() -> Any:
    try:
        import pennylane
    except ImportError as exc:
        raise ImportError(
            "PennyLaneEngine needs PennyLane; install it with `pip install qascade[pennylane]` "
            "(or `pip install pennylane`)."
        ) from exc
    return pennylane


def _apply_flat(qml: Any, flat: FlatCircuit, wires: list[Any], rows: Any) -> None:
    """Queue the PennyLane operations of a flat circuit; ``rows`` is (r, R), broadcast over r."""
    fixed = {
        "h": qml.Hadamard,
        "x": qml.PauliX,
        "y": qml.PauliY,
        "z": qml.PauliZ,
        "s": qml.S,
        "t": qml.T,
        "sx": qml.SX,
        "cx": qml.CNOT,
        "cy": qml.CY,
        "cz": qml.CZ,
        "swap": qml.SWAP,
        "ccx": qml.Toffoli,
    }
    adjoints = {"sdg": qml.S, "tdg": qml.T, "sxdg": qml.SX}
    rotations = {
        "rx": qml.RX,
        "ry": qml.RY,
        "rz": qml.RZ,
        "rxx": qml.IsingXX,
        "ryy": qml.IsingYY,
        "rzz": qml.IsingZZ,
    }
    for op in flat.operations:
        targets = [wires[q] for q in op.qubits]
        if op.name in fixed:
            fixed[op.name](wires=targets)
        elif op.name in adjoints:
            qml.adjoint(adjoints[op.name])(wires=targets)
        else:
            angle = rows[:, op.parameter] if op.parameter is not None else op.angle
            if op.name == "rzx":  # Z on the first qubit, X on the second
                qml.Hadamard(wires=targets[1])
                qml.IsingZZ(angle, wires=targets)
                qml.Hadamard(wires=targets[1])
            else:
                rotations[op.name](angle, wires=targets)


def _to_pennylane_observable(qml: Any, observable: SparsePauliOp, wires: list[Any]) -> Any:
    """Convert a Qiskit Pauli operator (little-endian labels) to a PennyLane operator."""
    paulis = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
    coefficients: list[float] = []
    words: list[Any] = []
    for coeff, word in observable_terms(observable):
        factors = [paulis[ch](wires=wires[q]) for q, ch in word]
        if not factors:
            factors = [qml.Identity(wires=wires[0])]
        words.append(qml.prod(*factors) if len(factors) > 1 else factors[0])
        coefficients.append(coeff)
    return qml.dot(coefficients, words) if len(words) > 1 else coefficients[0] * words[0]


class PennyLaneCompiledCircuit(_FlatCompiledCircuit):
    """A circuit compiled for :class:`PennyLaneEngine`.

    Use :meth:`PennyLaneEngine.compile` to create one. Besides the attributes of the shared
    base (``circuit``, ``observable``, ``observables``, ``flat``) it holds ``qnode``, the
    ``qml.QNode`` evaluating one block of internal parameter rows with parameter broadcasting.
    """

    def __init__(
        self,
        engine: PennyLaneEngine,
        circuit: QuantumCircuit,
        observable: SparsePauliOp | Sequence[SparsePauliOp],
        parameters: Sequence[Parameter] | None,
    ) -> None:
        qml = _import_pennylane()
        super().__init__(engine.max_batch_size, circuit, observable, parameters)
        n = self.flat.num_qubits
        device_wires = list(engine.device.wires) if engine.device.wires is not None else []
        if device_wires and len(device_wires) < n:
            raise ValueError(
                f"the circuit has {n} qubits but the PennyLane device has only "
                f"{len(device_wires)} wires."
            )
        wires = device_wires[:n] if device_wires else list(range(n))
        flat = self.flat
        measured = [_to_pennylane_observable(qml, o, wires) for o in self.observables]

        def program(rows: Any) -> Any:
            _apply_flat(qml, flat, wires, rows)
            return tuple(qml.expval(m) for m in measured)

        self.qnode = qml.QNode(program, engine.device, diff_method=None)

    def _evaluate(self, block: _Float) -> _Float:
        k = len(self.observables)
        if self.flat.num_parameters == 0:
            # Nothing to broadcast over: evaluate once and repeat for every row.
            single = np.asarray(self.qnode(block), dtype=np.float64).reshape(k)
            return np.tile(single, (block.shape[0], 1))
        result = self.qnode(block)
        return np.stack([np.asarray(r, dtype=np.float64).reshape(-1) for r in result], axis=1)


class PennyLaneEngine(ExpectationEngine):
    """Evaluate circuits with a PennyLane device, with batched parameter shift.

    The Qiskit circuit is converted at the engine boundary to a PennyLane quantum function that
    applies the matching operations (qubit ``q`` is the device's ``q``-th wire) with parameter
    broadcasting over the rows of a batch, and returns ``qml.expval`` of each observable,
    converted from a Qiskit ``SparsePauliOp`` (little-endian labels are mapped to the right
    wires) to a sum of Pauli words. The QNode uses ``diff_method=None``; gradients use the
    parameter-shift rule exactly as :class:`PrimitiveEngine` does, so they need the same gates:
    fixed gates ``h x y z s sdg t tdg sx sxdg cx cy cz swap ccx`` and the Pauli rotations
    ``rx, ry, rz, p, rxx, ryy, rzz, rzx`` with angle ``a * p + b`` in a single parameter.
    Anything else raises :class:`~qascade.exceptions.NotSupportedError` when compiling.

    Parameters
    ----------
    device : pennylane.devices.Device
        The device, for example ``qml.device("default.qubit")`` or
        ``qml.device("lightning.qubit", wires=n)``. A device with a finite number of shots gives
        estimates, and the engine is then not :attr:`exact`. A device that fixes its wires
        needs at least as many as the circuit has qubits.
    max_batch_size : int, optional
        Largest number of parameter sets per QNode call. ``None`` sends everything in one call.

    Examples
    --------
    >>> import pennylane as qml
    >>> import numpy as np
    >>> from qiskit.circuit import Parameter, QuantumCircuit
    >>> from qiskit.quantum_info import SparsePauliOp
    >>> theta = Parameter("theta")
    >>> qc = QuantumCircuit(1)
    >>> _ = qc.ry(theta, 0)
    >>> engine = PennyLaneEngine(qml.device("default.qubit"))
    >>> compiled = engine.compile(qc, SparsePauliOp("Z"))
    >>> value, grad = compiled.value_and_gradient(np.array([[np.pi / 3]]), wrt=[0])
    >>> bool(np.allclose([value[0], grad[0, 0]], [0.5, -np.sqrt(3) / 2]))
    True
    """

    def __init__(self, device: Any, *, max_batch_size: int | None = None) -> None:
        qml = _import_pennylane()
        if not isinstance(device, qml.devices.Device):
            raise TypeError(
                "device must be a PennyLane device, e.g. qml.device('default.qubit'); got "
                f"{type(device).__name__}."
            )
        self.device = device
        self.max_batch_size = (
            None if max_batch_size is None else _positive_int(max_batch_size, "max_batch_size")
        )

    @property
    def exact(self) -> bool:
        """True when the device is analytic (has no finite number of shots).

        Examples
        --------
        >>> import pennylane as qml  # doctest: +SKIP
        >>> PennyLaneEngine(qml.device("default.qubit")).exact  # doctest: +SKIP
        True
        """
        shots = getattr(self.device, "shots", None)
        total = getattr(shots, "total_shots", shots)
        return total is None or total == 0

    def compile(
        self,
        circuit: QuantumCircuit,
        observable: SparsePauliOp | Sequence[SparsePauliOp],
        parameters: Sequence[Parameter] | None = None,
    ) -> PennyLaneCompiledCircuit:
        """Convert a circuit and observable(s) to PennyLane for repeated evaluation.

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
        PennyLaneCompiledCircuit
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
        >>> import pennylane as qml  # doctest: +SKIP
        >>> engine = PennyLaneEngine(qml.device('default.qubit'))  # doctest: +SKIP
        >>> compiled = engine.compile(qc, SparsePauliOp('Z'))  # doctest: +SKIP
        >>> compiled.expectation(np.array([[np.pi / 3]])).round(6).tolist()  # doctest: +SKIP
        [0.5]
        """
        return PennyLaneCompiledCircuit(self, circuit, observable, parameters)

    def __repr__(self) -> str:
        name = getattr(self.device, "name", type(self.device).__name__)
        return f"PennyLaneEngine({name}, max_batch_size={self.max_batch_size})"
