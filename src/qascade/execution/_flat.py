"""A framework-neutral flat circuit, for engines that do not run Qiskit circuits.

:func:`flatten_circuit` turns an analysed Qiskit circuit into a :class:`FlatCircuit`: a plain
list of :class:`FlatOp` records that the PennyLane and Cirq engines (and later a native engine)
convert gate by gate. The conventions are the contract of the format:

* **Qubits.** ``FlatOp.qubits`` are Qiskit circuit qubit positions, ``0 .. num_qubits - 1``, in
  the gate's argument order (for ``cx`` the control first, for ``ccx`` two controls then the
  target, for ``rzx`` the qubit carrying Z first). Qubit ``q`` is the ``q``-th qubit of the
  circuit; Qiskit's little-endian convention only shows in basis-state labels and Pauli labels,
  see :func:`observable_terms`.
* **Angles.** Every rotation ``name(theta)`` for ``name`` in ``rx, ry, rz, rxx, ryy, rzz, rzx``
  means ``exp(-i * theta / 2 * P)`` with ``P`` the Pauli string of the gate. The angle is
  either ``FlatOp.parameter`` (the index into the row of *internal* parameters, one per
  parameter-dependent rotation occurrence, in circuit order, the very rows that
  ``_ShiftRuleCompiledCircuit._run`` receives) or, when ``parameter`` is ``None``, the constant
  ``FlatOp.angle``. A ``p`` gate is emitted as ``rz``: they differ by a global phase only.
* **Global phase** (of the circuit and of any gate) is dropped. It cannot change an expectation
  value, and the flat format is only used for expectation values.
* **Fixed gates** are ``h x y z s sdg t tdg sx sxdg cx cy cz swap ccx``. Barriers, delays and
  identities are dropped. Measurements, resets, control flow and every other gate raise
  :class:`~qascade.exceptions.NotSupportedError` naming the gate.
* **Initial state** is all zeros.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from qascade.exceptions import NotSupportedError
from qascade.execution._analysis import (
    CircuitAnalysis,
    analyze_circuit,
    check_observables,
    count_measurement_bases,
)
from qascade.execution._shift import _ShiftRuleCompiledCircuit

__all__: list[str] = []

_Float = NDArray[np.float64]

#: Pauli rotation gates; the angle is ``theta`` of ``exp(-i * theta / 2 * P)``.
ROTATIONS = frozenset({"rx", "ry", "rz", "rxx", "ryy", "rzz", "rzx"})
#: Gates without an angle.
FIXED = frozenset(
    {"h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg", "cx", "cy", "cz", "swap", "ccx"}
)
_IGNORED = frozenset({"barrier", "delay", "id"})


@dataclass(frozen=True)
class FlatOp:
    """One gate: lower-case ``name``, ``qubits`` and, for rotations, an angle source.

    Exactly one of ``parameter`` (index into the internal parameter row) and ``angle`` (a
    constant, in radians) is set for a rotation; both are ``None`` for a fixed gate.
    """

    name: str
    qubits: tuple[int, ...]
    parameter: int | None = None
    angle: float | None = None


@dataclass(frozen=True)
class FlatCircuit:
    """The gates of a circuit and the length of the internal parameter row they read."""

    num_qubits: int
    operations: tuple[FlatOp, ...]
    num_parameters: int


def flatten_circuit(analysis: CircuitAnalysis) -> FlatCircuit:
    """Convert an analysed circuit to the flat format.

    Raises
    ------
    NotSupportedError
        For any instruction that is not a supported gate, naming it, or when a
        parameter-dependent gate is not a supported rotation with an affine angle.
    """
    blocker = analysis.gradient_blocker
    if blocker is not None:
        raise NotSupportedError(f"cannot convert the circuit: {blocker.reason}.")
    operations: list[FlatOp] = []
    k = 0
    for info in analysis.instructions:
        name = info.name
        if info.kind == "non_unitary":
            raise NotSupportedError(f"cannot convert the circuit: {info.reason}.")
        if info.kind == "no_op" or name in _IGNORED:
            continue
        if info.kind == "rotation":
            flat_name = "rz" if name == "p" else name
            operations.append(FlatOp(flat_name, info.qubits, parameter=k))
            k += 1
        elif name in ROTATIONS or name == "p":
            angle = float(info.operation.params[0])
            operations.append(FlatOp("rz" if name == "p" else name, info.qubits, angle=angle))
        elif name in FIXED:
            operations.append(FlatOp(name, info.qubits))
        else:
            raise NotSupportedError(
                f"cannot convert gate '{name}' (instruction {info.position}, qubits "
                f"{list(info.qubits)}): it is not one of the supported gates "
                f"{sorted(ROTATIONS | {'p'})} and {sorted(FIXED)}. Decompose it first, e.g. "
                "with qiskit.transpile(circuit, basis_gates=['rx', 'ry', 'rz', 'cx'])."
            )
    return FlatCircuit(analysis.num_qubits, tuple(operations), k)


def observable_terms(observable: SparsePauliOp) -> list[tuple[float, tuple[tuple[int, str], ...]]]:
    """List a Hermitian observable as ``(coefficient, ((qubit, "X" | "Y" | "Z"), ...))`` terms.

    Qiskit labels are little-endian: the last character acts on qubit 0. The identity is the
    empty tuple. Coefficients are real (the observable has been validated as Hermitian).
    """
    terms: list[tuple[float, tuple[tuple[int, str], ...]]] = []
    for label, coeff in zip(observable.paulis.to_labels(), observable.coeffs, strict=True):
        n = len(label)
        word = tuple((n - 1 - i, ch) for i, ch in enumerate(label) if ch != "I")
        terms.append((float(coeff.real), tuple(sorted(word))))
    return terms


class _FlatCompiledCircuit(_ShiftRuleCompiledCircuit):
    """A compiled circuit for engines that convert the flat circuit to another framework.

    Subclasses implement ``_evaluate``: expectation values of the observables for a block of
    internal parameter rows. This class validates, flattens, chunks by ``max_batch_size`` and
    leaves gradients and accounting to the shared base classes.

    Attributes
    ----------
    circuit : qiskit.QuantumCircuit
        The circuit as given.
    observable : qiskit.quantum_info.SparsePauliOp or tuple of SparsePauliOp
        The simplified observable with real coefficients (a tuple for a sequence).
    observables : tuple of qiskit.quantum_info.SparsePauliOp
        The same as a tuple, a one-tuple for a single observable.
    flat : FlatCircuit
        The framework-neutral circuit.
    """

    def __init__(
        self,
        max_batch_size: int | None,
        circuit: QuantumCircuit,
        observable: SparsePauliOp | Sequence[SparsePauliOp],
        parameters: Sequence[Parameter] | None,
    ) -> None:
        analysis = analyze_circuit(circuit, parameters)
        checked, n_outputs = check_observables(observable, analysis.num_qubits)
        if analysis.num_qubits < 1:
            raise ValueError("the circuit must have at least one qubit.")
        super().__init__(
            analysis, n_outputs, 1 if n_outputs is None else count_measurement_bases(checked)
        )
        self.circuit = circuit
        self.observables = checked
        self.observable: Any = checked[0] if n_outputs is None else checked
        self.flat = flatten_circuit(analysis)
        self._max_batch_size = max_batch_size

    @abstractmethod
    def _evaluate(self, block: _Float) -> _Float:
        """Return the expectations for internal rows (r, R), shape (r, K) for K observables."""

    def _run(self, source_rows: _Float) -> _Float:
        total = source_rows.shape[0]
        chunk = self._max_batch_size or total
        parts = []
        for start in range(0, total, chunk):
            block = source_rows[start : start + chunk]
            evs = np.asarray(self._evaluate(block), dtype=np.float64)
            if evs.shape != (block.shape[0], len(self.observables)):
                raise RuntimeError(
                    f"the simulator returned expectation values of shape {evs.shape} for "
                    f"{block.shape[0]} parameter sets and {len(self.observables)} observable(s)."
                )
            parts.append(evs)
        out = np.concatenate(parts)
        return out if self.n_outputs is not None else out[:, 0]
