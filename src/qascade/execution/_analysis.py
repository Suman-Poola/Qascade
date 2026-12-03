"""Circuit analysis shared by the execution engines.

For every instruction of a circuit this module decides whether it is a fixed operation, a Pauli
rotation whose angle is an affine function ``a * p + b`` of exactly one user parameter, an
instruction that is ignored by an ideal simulator (barrier, delay), or something neither engine
can differentiate. The engines turn the result into a simulation plan (statevector) or into a
rewritten circuit with one internal parameter per gate occurrence (parameter shift).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import (
    ControlFlowOp,
    Parameter,
    ParameterExpression,
    QuantumCircuit,
)
from qiskit.circuit.library import (
    PhaseGate,
    RXGate,
    RXXGate,
    RYGate,
    RYYGate,
    RZGate,
    RZXGate,
    RZZGate,
)
from qiskit.quantum_info import Pauli, SparsePauliOp

__all__ = [
    "ROTATION_GATES",
    "CircuitAnalysis",
    "InstructionInfo",
    "Rotation",
    "analyze_circuit",
    "check_observable",
    "check_observables",
    "count_measurement_bases",
    "resolve_parameters",
]

#: Supported parameterised gates: name -> (gate class, Pauli letter per gate qubit).
#: ``R(theta) = exp(-i theta / 2 * P)``; ``p`` equals ``rz`` up to a global phase. For ``rzx``
#: Qiskit puts Z on the first gate qubit and X on the second.
ROTATION_GATES: dict[str, tuple[Any, tuple[str, ...]]] = {
    "rx": (RXGate, ("X",)),
    "ry": (RYGate, ("Y",)),
    "rz": (RZGate, ("Z",)),
    "p": (PhaseGate, ("Z",)),
    "rxx": (RXXGate, ("X", "X")),
    "ryy": (RYYGate, ("Y", "Y")),
    "rzz": (RZZGate, ("Z", "Z")),
    "rzx": (RZXGate, ("Z", "X")),
}

_ROTATION_LIST = ", ".join(ROTATION_GATES)
_AFFINE_ATOL = 1e-12

InstructionKind = Literal["no_op", "fixed", "rotation", "non_unitary", "unsupported"]


@dataclass(frozen=True)
class Rotation:
    """A Pauli rotation whose angle is ``coefficient * values[:, parameter_index] + offset``.

    Parameters
    ----------
    position : int
        Index of the instruction in ``circuit.data``.
    name : str
        Gate name, a key of :data:`ROTATION_GATES`.
    qubits : tuple of int
        Circuit qubit indices, in gate argument order.
    parameter_index : int
        Column of the user parameter in the ``values`` array.
    coefficient : float
        ``a`` in ``angle = a * p + b``; never zero.
    offset : float
        ``b`` in ``angle = a * p + b``.
    """

    position: int
    name: str
    qubits: tuple[int, ...]
    parameter_index: int
    coefficient: float
    offset: float

    @property
    def paulis(self) -> tuple[str, ...]:
        """Pauli letter acting on each gate qubit, in gate argument order."""
        return ROTATION_GATES[self.name][1]


@dataclass(frozen=True)
class InstructionInfo:
    """Classification of one instruction of the analysed circuit.

    Parameters
    ----------
    position : int
        Index of the instruction in ``circuit.data``.
    name : str
        Operation name.
    qubits : tuple of int
        Circuit qubit indices, in argument order.
    kind : {"no_op", "fixed", "rotation", "non_unitary", "unsupported"}
        ``"no_op"``: barrier or delay, identity for an ideal simulator.
        ``"fixed"``: no free parameters; ``operation`` is safe to append or simulate.
        ``"rotation"``: see ``rotation``.
        ``"non_unitary"``: measurement, reset or control flow.
        ``"unsupported"``: depends on parameters in a way neither engine can differentiate.
    operation : qiskit.circuit.Instruction
        The operation to use. For a rotation whose angle does not actually depend on its
        parameter (``a == 0``) this is a new gate with the constant angle bound.
    has_parameters : bool
        Whether the instruction depends on any free parameter.
    rotation : Rotation or None
        Set when ``kind == "rotation"``.
    reason : str or None
        For ``"non_unitary"`` and ``"unsupported"``, a description naming the instruction.
    """

    position: int
    name: str
    qubits: tuple[int, ...]
    kind: InstructionKind
    operation: Any
    has_parameters: bool
    rotation: Rotation | None = None
    reason: str | None = None


@dataclass(frozen=True)
class CircuitAnalysis:
    """Result of :func:`analyze_circuit`.

    Parameters
    ----------
    num_qubits : int
        Number of circuit qubits.
    parameters : tuple of qiskit.circuit.Parameter
        Column order of the ``values`` arrays.
    instructions : tuple of InstructionInfo
        One entry per instruction of ``circuit.data``, in order.
    """

    num_qubits: int
    parameters: tuple[Any, ...]
    instructions: tuple[InstructionInfo, ...]

    @property
    def rotations(self) -> tuple[Rotation, ...]:
        """All rotations with a parameter-dependent angle, in circuit order."""
        return tuple(i.rotation for i in self.instructions if i.rotation is not None)

    @property
    def shift_counts(self) -> NDArray[np.int64]:
        """Number of rotation occurrences per parameter column, shape ``(num_parameters,)``."""
        counts = np.zeros(len(self.parameters), dtype=np.int64)
        for rotation in self.rotations:
            counts[rotation.parameter_index] += 1
        return counts

    @property
    def gradient_blocker(self) -> InstructionInfo | None:
        """The first parameter-dependent instruction that is not a supported rotation."""
        for info in self.instructions:
            if info.has_parameters and info.kind != "rotation":
                return info
        return None


def resolve_parameters(circuit: Any, parameters: Sequence[Any] | None) -> tuple[Any, ...]:
    """Validate the column order of the ``values`` arrays.

    Parameters
    ----------
    circuit : qiskit.QuantumCircuit
        The circuit to be compiled.
    parameters : sequence of qiskit.circuit.Parameter or None
        Requested column order. ``None`` means ``tuple(circuit.parameters)`` (Qiskit's sorted
        order). Otherwise it must contain every circuit parameter exactly once; extra
        parameters that the circuit does not use are allowed.

    Returns
    -------
    tuple of qiskit.circuit.Parameter
        The column order.

    Raises
    ------
    TypeError
        If an entry is not a ``Parameter``.
    ValueError
        If an entry or a name is repeated, or a circuit parameter is missing.
    """
    if parameters is None:
        return tuple(circuit.parameters)
    if isinstance(parameters, (str, bytes, Parameter)):
        raise TypeError("parameters must be a sequence of qiskit Parameter objects.")
    resolved = tuple(parameters)
    for item in resolved:
        if not isinstance(item, Parameter):
            raise TypeError(
                f"parameters must contain qiskit Parameter objects; got {type(item).__name__} "
                f"({item!r})."
            )
    names = [p.name for p in resolved]
    if len(set(names)) != len(names):
        repeated = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"parameters contains repeated names: {repeated}.")
    given = set(resolved)
    missing = [p.name for p in circuit.parameters if p not in given]
    if missing:
        raise ValueError(
            f"parameters is missing circuit parameters {missing}; every parameter of the "
            "circuit needs a column."
        )
    return resolved


def check_observable(observable: Any, num_qubits: int) -> Any:
    """Validate an observable and return it as a Hermitian ``SparsePauliOp``.

    Parameters
    ----------
    observable : SparsePauliOp, Pauli or str
        The observable. A ``Pauli`` or a Pauli label is converted to a ``SparsePauliOp``.
    num_qubits : int
        Number of qubits of the circuit.

    Returns
    -------
    SparsePauliOp
        The simplified observable with real coefficients.

    Raises
    ------
    TypeError
        If the observable has an unsupported type or symbolic coefficients.
    ValueError
        If the qubit count differs from the circuit or the observable is not Hermitian.
    """
    if isinstance(observable, (Pauli, str)):
        observable = SparsePauliOp(observable)
    if not isinstance(observable, SparsePauliOp):
        raise TypeError(
            "observable must be a qiskit.quantum_info.SparsePauliOp (or a Pauli / Pauli label); "
            f"got {type(observable).__name__}."
        )
    if observable.coeffs.dtype == object:
        raise TypeError(
            "observable has symbolic (parameterised) coefficients; assign them before compiling."
        )
    if observable.num_qubits != num_qubits:
        raise ValueError(
            f"observable acts on {observable.num_qubits} qubits but the circuit has "
            f"{num_qubits}; they must match (layouts are applied by the engine)."
        )
    simplified = observable.simplify(atol=0.0, rtol=0.0)
    coeffs = np.asarray(simplified.coeffs, dtype=np.complex128)
    scale = max(1.0, float(np.max(np.abs(coeffs)))) if coeffs.size else 1.0
    if coeffs.size and float(np.max(np.abs(coeffs.imag))) > 1e-10 * scale:
        raise ValueError(
            "observable is not Hermitian: after simplification some Pauli coefficients are "
            "complex. Expectation values are only defined here for Hermitian observables."
        )
    return SparsePauliOp(simplified.paulis, coeffs.real.astype(np.float64))


def check_observables(
    observable: Any, num_qubits: int
) -> tuple[tuple[SparsePauliOp, ...], int | None]:
    """Validate one observable or a non-empty list/tuple of them.

    Returns
    -------
    observables : tuple of SparsePauliOp
        Every observable validated with :func:`check_observable` (a one-tuple for a single
        observable).
    n_outputs : int or None
        ``None`` for a single observable, the sequence length for a list or tuple.
    """
    if isinstance(observable, (list, tuple)):
        if len(observable) == 0:
            raise ValueError(
                "observable must be one observable or a non-empty sequence of observables; "
                "got an empty sequence."
            )
        return tuple(check_observable(o, num_qubits) for o in observable), len(observable)
    return (check_observable(observable, num_qubits),), None


def count_measurement_bases(observables: Sequence[SparsePauliOp]) -> int:
    """Count the qubit-wise-commuting groups needed to measure all observables together.

    The union of the non-identity Pauli terms of every observable is grouped with
    ``SparsePauliOp.group_commuting(qubit_wise=True)``; the result is at least 1. For example
    single-qubit ``Z`` observables on distinct qubits need one basis, and adding an ``X`` term
    needs a second.
    """
    labels: dict[str, None] = {}
    for obs in observables:
        for label in obs.paulis.to_labels():
            if set(label) != {"I"}:
                labels[label] = None
    if not labels:
        return 1
    groups = SparsePauliOp(list(labels)).group_commuting(qubit_wise=True)
    return max(1, len(groups))


def _as_real(value: Any) -> float | None:
    """Return ``value`` as a float if it is a real number, else None."""
    if isinstance(value, ParameterExpression):
        if value.parameters:
            return None
        value = value.numeric()
    try:
        number = complex(value)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(number.real) and math.isfinite(number.imag)):
        return None
    if abs(number.imag) > _AFFINE_ATOL * max(1.0, abs(number.real)):
        return None
    return float(number.real)


def _affine_angle(expression: Any) -> tuple[Any, float, float] | str:
    """Return ``(parameter, a, b)`` with ``expression == a * parameter + b``, or a reason."""
    free = tuple(expression.parameters)
    if len(free) != 1:
        names = sorted(p.name for p in free)
        return f"depends on {len(free)} parameters {names}; it must depend on exactly one"
    (parameter,) = free
    try:
        a = _as_real(expression.gradient(parameter))
        b = _as_real(expression.bind({parameter: 0.0}))
        check = _as_real(expression.bind({parameter: 1.0}))
    except (ArithmeticError, TypeError, ValueError, RuntimeError):
        a = b = check = None
    if a is None or b is None or check is None:
        return f"is not an affine function a*{parameter.name} + b with real a, b"
    if abs(check - (a + b)) > 1e-9 * max(1.0, abs(a), abs(b)):
        return f"is not an affine function a*{parameter.name} + b"
    return parameter, a, b


def _describe(name: str, position: int, qubits: tuple[int, ...]) -> str:
    return f"'{name}' (instruction {position}, qubits {list(qubits)})"


def _free_parameters(operation: Any) -> bool:
    if isinstance(operation, ControlFlowOp):
        return any(block.parameters for block in operation.blocks)
    return any(isinstance(x, ParameterExpression) and x.parameters for x in operation.params)


def analyze_circuit(circuit: Any, parameters: Sequence[Any] | None = None) -> CircuitAnalysis:
    """Classify every instruction of a circuit for the execution engines.

    This never raises for unsupported instructions; it records them, and each engine decides
    what it can handle.

    Parameters
    ----------
    circuit : qiskit.QuantumCircuit
        The circuit to analyse.
    parameters : sequence of qiskit.circuit.Parameter, optional
        Column order; see :func:`resolve_parameters`.

    Returns
    -------
    CircuitAnalysis
        The classification.

    Raises
    ------
    TypeError
        If ``circuit`` is not a ``QuantumCircuit`` or ``parameters`` is invalid.
    ValueError
        If ``parameters`` is invalid.

    Examples
    --------
    >>> from qiskit.circuit import Parameter, QuantumCircuit
    >>> p = Parameter("p")
    >>> qc = QuantumCircuit(1)
    >>> _ = qc.rx(2 * p + 0.3, 0)
    >>> rotation = analyze_circuit(qc).rotations[0]
    >>> rotation.name, rotation.coefficient, round(rotation.offset, 12)
    ('rx', 2.0, 0.3)
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(f"circuit must be a qiskit QuantumCircuit; got {type(circuit).__name__}.")
    resolved = resolve_parameters(circuit, parameters)
    column = {p: i for i, p in enumerate(resolved)}
    qubit_index = {q: i for i, q in enumerate(circuit.qubits)}
    infos = [
        _classify(position, instruction, qubit_index, column)
        for position, instruction in enumerate(circuit.data)
    ]
    return CircuitAnalysis(circuit.num_qubits, resolved, tuple(infos))


def _classify(
    position: int, instruction: Any, qubit_index: dict[Any, int], column: dict[Any, int]
) -> InstructionInfo:
    operation = instruction.operation
    name = operation.name
    qubits = tuple(qubit_index[q] for q in instruction.qubits)
    where = _describe(name, position, qubits)
    has_parameters = _free_parameters(operation)

    def info(kind: InstructionKind, **kwargs: Any) -> InstructionInfo:
        fields: dict[str, Any] = {"operation": operation, "has_parameters": has_parameters}
        fields.update(kwargs)
        return InstructionInfo(position=position, name=name, qubits=qubits, kind=kind, **fields)

    if isinstance(operation, ControlFlowOp):
        return info("non_unitary", reason=f"control-flow operation {where}")
    if name in ("measure", "reset"):
        return info("non_unitary", reason=f"non-unitary operation {where}")
    if not has_parameters:
        return info("no_op" if name in ("barrier", "delay") else "fixed")
    rotation_spec = ROTATION_GATES.get(name)
    if rotation_spec is None or not isinstance(operation, rotation_spec[0]):
        return info(
            "unsupported",
            reason=(
                f"gate {where} has free parameters but is not one of the supported Pauli "
                f"rotations ({_ROTATION_LIST}) with an affine angle"
            ),
        )
    expression = operation.params[0]
    affine = _affine_angle(expression)
    if isinstance(affine, str):
        return info("unsupported", reason=f"the angle {expression} of gate {where} {affine}")
    parameter, a, b = affine
    if a == 0.0:
        # The angle does not actually vary: treat the gate as fixed, with the constant bound.
        return info("fixed", operation=rotation_spec[0](b), has_parameters=False)
    rotation = Rotation(position, name, qubits, column[parameter], a, b)
    return info("rotation", rotation=rotation)
