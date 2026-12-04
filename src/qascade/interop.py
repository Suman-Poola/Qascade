"""Write the circuit in Cirq or PennyLane and convert it to a Qiskit model circuit.

:class:`~qascade.CircuitRegressor` takes a Qiskit circuit with Qiskit parameters. The functions
here build one from a circuit written in another framework, so the model can be authored there:

>>> circuit, features, weights = from_cirq(cirq_circuit, [x], [w])  # doctest: +SKIP
>>> model = CircuitRegressor(circuit, features, weights)  # doctest: +SKIP

The converters are explicit (the learner does not detect foreign circuits), so the learner's
parameters stay plain, cloneable and exactly what the user passed.

* **Global phase** is dropped or ignored everywhere: a Cirq ``PowGate`` with exponent ``t`` is
  converted to the Qiskit gate with angle ``pi * t`` up to a global phase, and a
  ``global_shift`` is ignored. Global phase cannot change an expectation value.
* **Angles** must be affine in one parameter, ``a * p + b``, so that gradients (parameter shift)
  are available. Anything else raises :class:`~qascade.exceptions.NotSupportedError`.
* **Qubits** map to Qiskit qubit indices ``0 .. n - 1`` in the order documented per function.
* **Observables** convert to ``SparsePauliOp`` with Qiskit's little-endian labels, the inverse of
  what the PennyLane and Cirq engines do.

The frameworks are optional dependencies (``pip install "qascade[cirq]"`` or
``"qascade[pennylane]"``) and are imported only when a function needs them.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from qiskit.circuit import Parameter, ParameterVector, QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import SparsePauliOp

from qascade.exceptions import NotSupportedError

__all__ = ["from_cirq", "from_pennylane", "observable_from_cirq", "observable_from_pennylane"]

_Angle = Any  # a float or a qiskit ParameterExpression


def _need(framework: str, package: str, extra: str) -> Any:
    try:
        return importlib.import_module(framework)
    except ImportError as exc:
        raise ImportError(
            f"this function needs {package}; install it with `pip install qascade[{extra}]` "
            f"(or `pip install {package}`)."
        ) from exc


def _angle(parameter: Parameter | None, slope: float, offset: float) -> _Angle:
    """Return ``slope * parameter + offset`` as a Qiskit angle (a float without a parameter)."""
    if parameter is None or slope == 0.0:
        return float(offset)
    expression = parameter if slope == 1.0 else slope * parameter
    return expression if offset == 0.0 else expression + offset


def _apply_matrix(qc: QuantumCircuit, matrix: Any, qubits: Sequence[int]) -> None:
    """Append a fixed unitary given in big-endian order of ``qubits`` (first = most significant).

    Qiskit's matrices are little-endian, so the qubits are passed reversed.
    """
    qc.append(UnitaryGate(np.asarray(matrix, dtype=complex)), list(reversed(list(qubits))))


# --------------------------------------------------------------------------------- Cirq


def _cirq_affine(sympy: Any, expression: Any, known: dict[Any, Parameter], where: str) -> Any:
    """Return ``(parameter, slope, offset)`` of a gate exponent ``slope * symbol + offset``."""
    try:
        expr = sympy.sympify(expression)
    except (sympy.SympifyError, TypeError) as exc:
        raise NotSupportedError(f"cannot read the exponent {expression!r} of {where}.") from exc
    free = expr.free_symbols
    if not free:
        try:
            return None, 0.0, float(expr)
        except TypeError as exc:
            raise NotSupportedError(f"the exponent {expr} of {where} is not real.") from exc
    unknown = [s for s in free if s not in known]
    if unknown:
        raise ValueError(
            f"the exponent {expr} of {where} uses {sorted(map(str, unknown))}, which are "
            "neither feature nor weight symbols."
        )
    if len(free) > 1:
        raise NotSupportedError(
            f"the exponent {expr} of {where} depends on several symbols "
            f"{sorted(map(str, free))}; it must be affine in one symbol, a * s + b. Use one "
            "gate per symbol, or compute the product outside the circuit."
        )
    (symbol,) = free
    derivative = sympy.diff(expr, symbol)
    if derivative.free_symbols:
        raise NotSupportedError(
            f"the exponent {expr} of {where} is not affine in {symbol}; it must be a * s + b "
            "so that gradients exist."
        )
    return known[symbol], float(derivative), float(expr.subs(symbol, 0))


def from_cirq(
    circuit: Any,
    feature_symbols: Sequence[Any],
    weight_symbols: Sequence[Any],
    *,
    qubits: Sequence[Any] | None = None,
) -> tuple[QuantumCircuit, tuple[Parameter, ...], tuple[Parameter, ...]]:
    """Convert a ``cirq.Circuit`` with ``sympy`` symbols to a Qiskit circuit and parameters.

    Parameters
    ----------
    circuit : cirq.Circuit
        The circuit, acting on the all-zero state, without measurements. Gates may be
        parameterised by ``sympy`` symbols in their exponent or angle (``cirq.rx(s)``,
        ``cirq.ZZ ** (2 * s)``, ...).
    feature_symbols, weight_symbols : sequence of sympy.Symbol
        The symbols that carry the input features (in feature order) and the trainable weights
        (in weight order). Every symbol used by the circuit must be in one of them; a listed
        symbol the circuit does not use is allowed.
    qubits : sequence of cirq.Qid, optional
        The qubit order: ``qubits[i]`` becomes Qiskit qubit ``i``. Default: the circuit's qubits
        in Cirq's sort order (``sorted(circuit.all_qubits())``, so ``cirq.LineQubit(i)`` is
        qubit ``i``). Pass it to include idle qubits or to choose another order.

    Returns
    -------
    circuit : qiskit.QuantumCircuit
    feature_parameters, weight_parameters : tuple of qiskit.circuit.Parameter
        One Qiskit ``Parameter`` per symbol, named like the symbol, in the order given.

    Raises
    ------
    NotSupportedError
        For measurements, symbolic gates that are not one of the supported rotations, and
        exponents that are not ``a * s + b`` in a single symbol.

    Notes
    -----
    Supported symbolic gates: ``XPowGate``, ``YPowGate``, ``ZPowGate`` (so ``cirq.rx``,
    ``cirq.ry``, ``cirq.rz``), ``XXPowGate``, ``YYPowGate``, ``ZZPowGate``, ``CZPowGate`` and
    ``CNotPowGate``. A ``PowGate`` with exponent ``t`` is the rotation by ``pi * t`` up to a
    global phase, which is dropped. Gates without symbols can be any gate that has a unitary
    (``H``, ``S``, ``T``, ``CNOT``, ``CZ``, ``SWAP``, ``CCX`` and ``cirq.MatrixGate`` are
    converted exactly; other fixed gates become a Qiskit unitary gate, which the Qiskit-circuit
    engines run but the PennyLane and Cirq engines do not convert back).

    Examples
    --------
    >>> import cirq, sympy  # doctest: +SKIP
    >>> a, b = cirq.LineQubit.range(2)  # doctest: +SKIP
    >>> x, w = sympy.symbols("x w")  # doctest: +SKIP
    >>> gates = [cirq.rx(x).on(a), cirq.CNOT(a, b), cirq.ry(w).on(b)]  # doctest: +SKIP
    >>> circuit = cirq.Circuit(gates)  # doctest: +SKIP
    >>> qc, features, weights = from_cirq(circuit, [x], [w])  # doctest: +SKIP
    """
    cirq = _need("cirq", "cirq-core", "cirq")
    import sympy

    feats, wts = list(feature_symbols), list(weight_symbols)
    for s in feats + wts:
        if not isinstance(s, sympy.Symbol):
            raise TypeError(f"feature and weight symbols must be sympy.Symbol objects; got {s!r}.")
    if len(set(feats + wts)) != len(feats + wts):
        raise ValueError("feature_symbols and weight_symbols must be distinct symbols.")
    known = {s: Parameter(str(s)) for s in feats + wts}

    order = list(qubits) if qubits is not None else sorted(circuit.all_qubits())
    index = {q: i for i, q in enumerate(order)}
    if len(index) != len(order):
        raise ValueError("qubits must not repeat.")
    missing = [q for q in circuit.all_qubits() if q not in index]
    if missing:
        raise ValueError(f"the circuit uses qubits {sorted(missing)} that are not in qubits.")
    qc = QuantumCircuit(max(len(order), 1))

    for op in circuit.all_operations():
        op = op.untagged
        where = f"operation {op!r}"
        if cirq.is_measurement(op):
            raise NotSupportedError(
                f"{where} is a measurement; expectation-value models have no measurements. "
                "Remove it and pass an observable instead."
            )
        gate = op.gate
        q = [index[x] for x in op.qubits]
        if isinstance(gate, cirq.IdentityGate):
            continue
        if isinstance(gate, (cirq.XPowGate, cirq.YPowGate, cirq.ZPowGate)):
            method = (
                qc.rx
                if isinstance(gate, cirq.XPowGate)
                else qc.ry
                if isinstance(gate, cirq.YPowGate)
                else qc.rz
            )
            p, a, b = _cirq_affine(sympy, gate.exponent, known, where)
            method(_angle(p, a * math.pi, b * math.pi), q[0])
        elif isinstance(gate, (cirq.XXPowGate, cirq.YYPowGate, cirq.ZZPowGate)):
            method = (
                qc.rxx
                if isinstance(gate, cirq.XXPowGate)
                else qc.ryy
                if isinstance(gate, cirq.YYPowGate)
                else qc.rzz
            )
            p, a, b = _cirq_affine(sympy, gate.exponent, known, where)
            method(_angle(p, a * math.pi, b * math.pi), q[0], q[1])
        elif isinstance(gate, (cirq.CZPowGate, cirq.CXPowGate)):
            p, a, b = _cirq_affine(sympy, gate.exponent, known, where)
            is_cx = isinstance(gate, cirq.CXPowGate)
            if p is None and b == 1.0:
                (qc.cx if is_cx else qc.cz)(q[0], q[1])
            else:
                if is_cx:
                    qc.h(q[1])
                # diag(1, 1, 1, exp(i t)) = Rz_a(t/2) Rz_b(t/2) Rzz(-t/2) up to a global phase,
                # with t = pi * (a * s + b).
                half = _angle(p, a * math.pi / 2, b * math.pi / 2)
                qc.rz(half, q[0])
                qc.rz(half, q[1])
                qc.rzz(_angle(p, -a * math.pi / 2, -b * math.pi / 2), q[0], q[1])
                if is_cx:
                    qc.h(q[1])
        elif cirq.is_parameterized(op):
            raise NotSupportedError(
                f"{where} is parameterised, but only the rotations X/Y/Z/XX/YY/ZZ, CZ and CNOT "
                "powers can carry symbols. Express the gate with those, e.g. cirq.rx, cirq.ry, "
                "cirq.rz or cirq.ZZ ** s."
            )
        elif isinstance(gate, cirq.HPowGate) and float(gate.exponent) == 1.0:
            qc.h(q[0])
        elif isinstance(gate, cirq.SwapPowGate) and float(gate.exponent) == 1.0:
            qc.swap(q[0], q[1])
        elif isinstance(gate, cirq.CCXPowGate) and float(gate.exponent) == 1.0:
            qc.ccx(q[0], q[1], q[2])
        elif cirq.has_unitary(op):
            _apply_matrix(qc, cirq.unitary(op), q)
        else:
            raise NotSupportedError(f"{where} has no unitary and cannot be converted.")
    return qc, tuple(known[s] for s in feats), tuple(known[s] for s in wts)


def observable_from_cirq(observable: Any, qubits: Sequence[Any]) -> SparsePauliOp:
    """Convert a ``cirq.PauliSum`` or ``cirq.PauliString`` to a ``SparsePauliOp``.

    Parameters
    ----------
    observable : cirq.PauliSum or cirq.PauliString
        A Hermitian sum of Pauli strings with real coefficients, e.g.
        ``cirq.Z(a) * cirq.Z(b) + 0.5 * cirq.X(a)``.
    qubits : sequence of cirq.Qid
        The qubit order used by :func:`from_cirq`: ``qubits[i]`` is Qiskit qubit ``i``, and the
        label is little-endian (qubit 0 is the last character).

    Raises
    ------
    ValueError
        If a term acts on a qubit that is not in ``qubits`` or has a complex coefficient.

    Examples
    --------
    >>> import cirq  # doctest: +SKIP
    >>> a, b = cirq.LineQubit.range(2)  # doctest: +SKIP
    >>> observable_from_cirq(cirq.Z(a) * cirq.Z(b) + 0.5 * cirq.X(a), [a, b])  # doctest: +SKIP
    SparsePauliOp(['ZZ', 'IX'],
                  coeffs=[1. +0.j, 0.5+0.j])
    """
    cirq = _need("cirq", "cirq-core", "cirq")
    order = list(qubits)
    index = {q: i for i, q in enumerate(order)}
    sparse: list[tuple[str, list[int], float]] = []
    for string in cirq.PauliSum.wrap(observable):
        coeff = complex(string.coefficient)
        if abs(coeff.imag) > 1e-12:
            raise ValueError(f"the observable has a complex coefficient {coeff}; it must be real.")
        word = ""
        where: list[int] = []
        for qubit, pauli in string.items():
            if qubit not in index:
                raise ValueError(f"the observable acts on {qubit!r}, which is not in qubits.")
            word += str(pauli)
            where.append(index[qubit])
        sparse.append((word, where, coeff.real))
    return SparsePauliOp.from_sparse_list(sparse, num_qubits=max(len(order), 1)).simplify()


# ----------------------------------------------------------------------------- PennyLane

_PL_FIXED = {
    "Hadamard": "h",
    "PauliX": "x",
    "PauliY": "y",
    "PauliZ": "z",
    "S": "s",
    "T": "t",
    "SX": "sx",
    "CNOT": "cx",
    "CY": "cy",
    "CZ": "cz",
    "SWAP": "swap",
    "Toffoli": "ccx",
}
_PL_ROTATIONS = {
    "RX": "rx",
    "RY": "ry",
    "RZ": "rz",
    "PhaseShift": "p",
    "IsingXX": "rxx",
    "IsingYY": "ryy",
    "IsingZZ": "rzz",
}
_PL_IGNORED = {"Identity", "Barrier"}
_PL_MAX_DEPTH = 8

#: One recorded gate: (kind, name, wire indices, numeric data); kind is "fixed", "rotation"
#: or "matrix".
_Record = tuple[str, str, tuple[int, ...], np.ndarray]


def _pl_expand(op: Any, wire_index: dict[Any, int], out: list[_Record], depth: int = 0) -> None:
    name = op.name
    if name in _PL_IGNORED:
        return
    try:
        qubits = tuple(wire_index[w] for w in op.wires)
    except KeyError as exc:
        raise ValueError(
            f"operation {op!r} acts on wire {exc.args[0]!r}, which is not in the wires of the "
            "circuit."
        ) from exc
    if name in _PL_FIXED:
        out.append(("fixed", _PL_FIXED[name], qubits, np.zeros(0)))
    elif name in _PL_ROTATIONS:
        out.append(("rotation", _PL_ROTATIONS[name], qubits, np.asarray(op.data, dtype=float)))
    elif not op.data and op.has_matrix:
        out.append(("matrix", name, qubits, np.asarray(op.matrix(), dtype=complex)))
    elif op.has_decomposition and depth < _PL_MAX_DEPTH:
        for sub in op.decomposition():
            _pl_expand(sub, wire_index, out, depth + 1)
    else:
        raise NotSupportedError(
            f"cannot convert the PennyLane operation {op!r}: it is not a supported gate and has "
            f"no decomposition into supported gates. Supported: {sorted(_PL_ROTATIONS)}, "
            f"{sorted(_PL_FIXED)}, operations without parameters that have a matrix, and "
            "anything that decomposes into those (templates such as AngleEmbedding, "
            "StronglyEntanglingLayers, BasicEntanglerLayers, Rot, CRX)."
        )


def _shape(spec: int | Sequence[int], what: str) -> tuple[int, ...]:
    shape = (int(spec),) if isinstance(spec, (int, np.integer)) else tuple(int(s) for s in spec)
    if any(s < 0 for s in shape):
        raise ValueError(f"{what} must be a non-negative int or a tuple of them; got {spec!r}.")
    return shape


def from_pennylane(
    qfunc: Any,
    n_wires: int | Sequence[Any],
    feature_args: int | Sequence[int],
    weight_args: int | Sequence[int],
    *,
    feature_name: str = "x",
    weight_name: str = "w",
) -> tuple[QuantumCircuit, tuple[Parameter, ...], tuple[Parameter, ...]]:
    """Convert a PennyLane quantum function ``qfunc(x, w)`` to a Qiskit circuit and parameters.

    Parameters
    ----------
    qfunc : callable or pennylane.tape.QuantumScript
        A function ``qfunc(x, w)`` that queues PennyLane operations, where ``x`` is an array of
        the shape ``feature_args`` (the features) and ``w`` an array of the shape
        ``weight_args`` (the weights). Its return value (measurements) is ignored: pass the
        observable separately. A ``QuantumScript`` or ``QuantumTape`` is accepted for a circuit
        without parameters (``feature_args=0``, ``weight_args=0``); a ``QNode`` is unwrapped to
        its function.
    n_wires : int or sequence
        Number of wires ``0 .. n - 1``, or the wire labels in order: the ``i``-th wire becomes
        Qiskit qubit ``i``.
    feature_args, weight_args : int or tuple of int
        Shape of ``x`` and ``w``. They are flattened in C order: entry ``k`` of the flattened
        features is ``feature_parameters[k]``.
    feature_name, weight_name : str
        Names of the Qiskit parameters (``x[0]``, ``x[1]``, ..., ``w[0]``, ...).

    Returns
    -------
    circuit : qiskit.QuantumCircuit
    feature_parameters, weight_parameters : tuple of qiskit.circuit.Parameter

    Raises
    ------
    NotSupportedError
        For an operation that is not supported and cannot be decomposed, an angle that is not
        ``a * p + b`` in a single entry of ``x`` or ``w``, or a circuit whose structure depends
        on the parameter values.

    Notes
    -----
    **How the function is traced.** It is run with plain NumPy arrays, ``n + 2`` times for ``n``
    parameters: once at a base point, once per parameter shifted by 0.1 (the change of each
    operation angle gives its slope in that parameter, and the angle at the base point its
    offset), and once at a second random point that checks the angles really are affine. The
    recorded operations (after expanding templates with their decompositions) must be identical
    in every run. Each operation angle is therefore ``a * p + b`` in at most one entry ``p`` of
    ``x`` or ``w``; products of two parameters (such as feature times weight) and non-linear
    functions raise an error. Python control flow that depends on parameter values is not
    supported (a change of structure is reported when the probes see it, so a branch that none
    of the probe points crosses goes unnoticed).

    **Gates.** ``RX RY RZ PhaseShift IsingXX IsingYY IsingZZ Hadamard PauliX PauliY PauliZ S T
    SX CNOT CY CZ SWAP Toffoli`` are converted directly (``PhaseShift`` becomes the Qiskit ``p``
    gate; global phase is dropped). Anything else is replaced by its decomposition (``Rot``,
    ``CRX``, ``CRY``, ``CRZ``, ``MultiRZ``, ``AngleEmbedding``, ``StronglyEntanglingLayers``,
    ``BasicEntanglerLayers``, ...), recursively, and a parameter-free operation with a matrix
    becomes a Qiskit unitary gate.

    Examples
    --------
    >>> import pennylane as qml  # doctest: +SKIP
    >>> def qfunc(x, w):
    ...     qml.RX(x[0], wires=0)
    ...     qml.CNOT(wires=[0, 1])
    ...     qml.RY(2 * w[0], wires=1)
    >>> qc, features, weights = from_pennylane(qfunc, 2, 1, 1)  # doctest: +SKIP
    """
    qml = _need("pennylane", "pennylane", "pennylane")
    labels = list(range(n_wires)) if isinstance(n_wires, (int, np.integer)) else list(n_wires)
    wire_index = {w: i for i, w in enumerate(labels)}
    if len(wire_index) != len(labels):
        raise ValueError("n_wires must not repeat a wire.")
    f_shape, w_shape = _shape(feature_args, "feature_args"), _shape(weight_args, "weight_args")
    n_f, n_w = int(np.prod(f_shape)), int(np.prod(w_shape))
    n = n_f + n_w
    if feature_name == weight_name:
        raise ValueError("feature_name and weight_name must differ.")
    features = ParameterVector(feature_name, n_f)
    weights = ParameterVector(weight_name, n_w)
    flat_parameters: list[Parameter] = [*features, *weights]

    step = 0.1
    p0 = np.zeros(n)
    p1 = np.zeros(n)
    if isinstance(qfunc, qml.tape.QuantumScript):
        if n:
            raise ValueError("a tape has no inputs: use feature_args=0 and weight_args=0.")
        records: list[_Record] = []
        for op in qfunc.operations:
            _pl_expand(op, wire_index, records)
        runs = [records]
    else:
        function = getattr(qfunc, "func", qfunc)  # unwrap a QNode
        if not callable(function):
            raise TypeError("qfunc must be a callable, a QuantumScript or a QNode.")

        def trace(point: np.ndarray) -> list[_Record]:
            args = (point[:n_f].reshape(f_shape), point[n_f:].reshape(w_shape))
            out: list[_Record] = []
            for op in qml.tape.make_qscript(function)(*args).operations:
                _pl_expand(op, wire_index, out)
            return out

        rng = np.random.default_rng(20240607)
        p0 = rng.uniform(0.2, 0.9, size=n)
        p1 = rng.uniform(0.2, 0.9, size=n)
        runs = [trace(p0)]
        runs += [trace(p0 + step * np.eye(n)[i]) for i in range(n)]
        runs.append(trace(p1))

    base = runs[0]
    for run in runs[1:]:
        if [r[:3] for r in run] != [r[:3] for r in base]:
            raise NotSupportedError(
                "the PennyLane circuit has a different structure for different parameter "
                "values (control flow on parameter values?); it cannot be converted."
            )

    qc = QuantumCircuit(max(len(labels), 1))
    for k, (kind, name, qubits, data) in enumerate(base):
        if kind == "matrix":
            if any(not np.allclose(run[k][3], data) for run in runs[1:]):
                raise NotSupportedError(
                    f"the matrix of operation {name} depends on the parameters; only rotations "
                    "can be parameterised."
                )
            _apply_matrix(qc, data, qubits)
        elif kind == "fixed":
            getattr(qc, name)(*qubits)
        elif n == 0:
            getattr(qc, name)(float(data[0]), *qubits)
        else:
            slopes = np.array([(run[k][3][0] - data[0]) / step for run in runs[1:-1]])
            slopes[np.abs(slopes) < 1e-9] = 0.0
            offset = float(data[0] - slopes @ p0)
            if abs(runs[-1][k][3][0] - (offset + slopes @ p1)) > 1e-7:
                raise NotSupportedError(
                    f"the angle of the {name} gate on wire(s) {list(qubits)} is not affine in "
                    "the parameters (a * p + b); gradients need affine angles."
                )
            active = np.flatnonzero(slopes)
            if len(active) > 1:
                names = [flat_parameters[i].name for i in active]
                raise NotSupportedError(
                    f"the angle of the {name} gate on wire(s) {list(qubits)} depends on several "
                    f"parameters {names}; it must depend on a single entry of the features or "
                    "weights (a * p + b). Compute products outside the circuit."
                )
            if len(active) == 0:
                getattr(qc, name)(offset, *qubits)
            else:
                i = int(active[0])
                getattr(qc, name)(_angle(flat_parameters[i], float(slopes[i]), offset), *qubits)
    return qc, tuple(features), tuple(weights)


def observable_from_pennylane(observable: Any, wires: int | Sequence[Any]) -> SparsePauliOp:
    """Convert a PennyLane operator made of Pauli terms to a ``SparsePauliOp``.

    Parameters
    ----------
    observable : pennylane.operation.Operator
        A Hermitian Pauli operator or sum, for example ``qml.PauliZ(0) @ qml.PauliZ(1)`` or
        ``qml.Hamiltonian([1.0, 0.5], [qml.PauliZ(0), qml.PauliX(1)])``. It must have a Pauli
        representation (``observable.pauli_rep``).
    wires : int or sequence
        The wires as given to :func:`from_pennylane`: the ``i``-th wire is Qiskit qubit ``i``.
        The label is little-endian (qubit 0 is the last character).

    Raises
    ------
    ValueError
        If the operator is not a combination of Pauli terms, acts on an unknown wire, or has a
        complex coefficient.

    Examples
    --------
    >>> import pennylane as qml  # doctest: +SKIP
    >>> observable = qml.PauliZ(0) @ qml.PauliZ(1) + 0.5 * qml.PauliX(0)  # doctest: +SKIP
    >>> observable_from_pennylane(observable, 2)  # doctest: +SKIP
    SparsePauliOp(['ZZ', 'IX'],
                  coeffs=[1. +0.j, 0.5+0.j])
    """
    _need("pennylane", "pennylane", "pennylane")
    labels = list(range(wires)) if isinstance(wires, (int, np.integer)) else list(wires)
    index = {w: i for i, w in enumerate(labels)}
    rep = observable.pauli_rep
    if rep is None:
        raise ValueError(
            f"{observable!r} is not a combination of Pauli terms (X, Y, Z, identity); "
            "convert it to a Pauli sum first."
        )
    sparse: list[tuple[str, list[int], float]] = []
    for word, coeff in rep.items():
        value = complex(coeff)
        if abs(value.imag) > 1e-12:
            raise ValueError(f"the observable has a complex coefficient {value}; it must be real.")
        chars = ""
        where: list[int] = []
        for wire, pauli in word.items():
            if wire not in index:
                raise ValueError(f"the observable acts on wire {wire!r}, which is not in wires.")
            chars += pauli
            where.append(index[wire])
        sparse.append((chars, where, value.real))
    return SparsePauliOp.from_sparse_list(sparse, num_qubits=max(len(labels), 1)).simplify()
