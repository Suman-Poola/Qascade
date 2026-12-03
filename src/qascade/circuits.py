"""Feature maps, the QCNN and hardware-efficient ansatze and readout observables.

This module only builds Qiskit circuits; it never executes them. Every parameterised gate the
ansatz emits is an ``rz`` or ``ry`` rotation whose angle is a bare
:class:`~qiskit.circuit.Parameter`, and the only entangling gate is ``cx``, so the two-term
parameter-shift rule applies to every weight.

QCNN layout
-----------
The ansatz works on an ordered list of *active* qubits, initially ``[0, 1, ..., n - 1]``. A
*level* is ``conv_reps`` convolution layers followed by one pooling layer.

* **Convolution layer** on ``m`` active qubits ``A``: :func:`conv_block` on the even pairs
  ``(A[0], A[1]), (A[2], A[3]), ...``, then on the odd pairs ``(A[1], A[2]), (A[3], A[4]), ...``,
  then, when ``m > 2``, on the wrap-around pair ``(A[m - 1], A[0])``. With exactly two active
  qubits there is a single block ``(A[0], A[1])`` (the wrap pair would duplicate it), so a layer
  has ``m`` blocks when ``m >= 3`` and one block when ``m == 2``.
* **Pooling layer**: :func:`pool_block` on ``(source, sink) = (A[2i], A[2i + 1])``; each source is
  removed from the active set and never acted on again. With an odd ``m`` the last active qubit
  is unpaired and stays active. The surviving active list is ``A[1::2]`` plus ``A[-1]`` when
  ``m`` is odd, so the number of active qubits goes from ``m`` to ``ceil(m / 2)`` and the last
  qubit ``n - 1`` always survives.

Hence ``depth=None`` (pool until one qubit is active) uses ``ceil(log2(n_qubits))`` levels and
reads out qubit ``n_qubits - 1``. A ``depth`` larger than that maximum raises ``ValueError``.

Weights
-------
A convolution block has three parameters ``(t0, t1, t2)`` and a pooling block two
``(t0, t1)``. Each convolution repetition is its own layer with its own parameters. With
``share_weights=True`` all blocks of a layer share one parameter set, so the ansatz has
``L * (3 * conv_reps + 2)`` parameters for ``L`` levels (3 per convolution layer, 2 per pooling
layer). With ``share_weights=False`` every block has its own parameters, giving
``sum_l (3 * conv_reps * c(m_l) + 2 * floor(m_l / 2))`` parameters, where ``m_l`` is the number
of active qubits at the start of level ``l`` and ``c(m) = m`` for ``m >= 3``, ``c(2) = 1``.

All weights are elements of one :class:`~qiskit.circuit.ParameterVector` named
``parameter_prefix``. Indices are allocated in circuit order: level by level; inside a level the
convolution repetitions in order, then the pooling layer; inside a layer (unshared case) the
blocks in application order (even pairs, odd pairs, wrap pair; pools in pair order); inside a
block ``(t0, t1, t2)`` or ``(t0, t1)``. This order equals the sorted order of
``circuit.parameters``.

Redundant weights
-----------------
In a level with exactly two active qubits ``(a, b)`` (always the last level when
``depth=None``), the ``rz(t0, a)`` of each convolution block commutes with everything that
follows on ``a`` (``cx`` gates with ``a`` as control, and ``cx``-diagonal-``cx`` products, which
are diagonal) until ``a`` is discarded by the pooling block, so **the first parameter of every
convolution block in a two-qubit level never changes the readout** and its gradient is exactly
zero. The parameter is kept so that the counts and the order above stay simple. (The pooling
block has no such parameter: it applies no rotation to the source.)

All-zero weights
----------------
With every weight equal to zero the convolution block is exactly a SWAP of its two qubits and
the pooling block is ``rz(-pi/2)`` on the sink followed by ``cx(sink, source)`` and
``cx(source, sink)``, which maps ``Z`` on the sink to ``Z`` on the source as it was before the
block. The ansatz is then a Clifford circuit that maps each readout ``Z`` to ``Z`` on a single
input qubit, so with the ``ry`` angle feature map the readout is the mean of ``cos`` of the
angles on as many input qubits as there are readout qubits (for two qubits it is
``cos(x[1])``). Zero weights are a valid but uninformative starting point; random initial
weights are recommended.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import pi
from numbers import Integral, Real
from typing import Any

import numpy as np
from numpy.typing import NDArray
from qiskit.circuit import Parameter, ParameterExpression, ParameterVector, QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

__all__ = [
    "PairwiseProducts",
    "angle_feature_map",
    "build_qcnn",
    "conv_block",
    "get_ansatz",
    "get_feature_map",
    "hardware_efficient_ansatz",
    "iqp_feature_map",
    "pool_block",
    "qcnn_ansatz",
    "readout_observable",
    "register_ansatz",
    "register_feature_map",
    "zz_feature_map",
]

_AXES = ("rx", "ry", "rz")


# --------------------------------------------------------------------------------------------
# validation helpers
# --------------------------------------------------------------------------------------------


def _check_int(value: object, name: str, minimum: int) -> int:
    """Return ``value`` as an ``int`` after checking its type and lower bound."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__} {value!r}.")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {result}.")
    return result


def _check_prefix(value: object, name: str) -> str:
    """Return a validated, non-empty parameter-name prefix."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__} {value!r}.")
    if not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _check_axes(axes: object) -> tuple[str, ...]:
    """Normalise ``axes`` to a non-empty tuple of rotation names."""
    if isinstance(axes, str):
        axes = (axes,)
    if not isinstance(axes, Sequence):
        raise TypeError(
            f"axes must be a sequence of rotation names such as ('ry',), "
            f"got {type(axes).__name__} {axes!r}."
        )
    if len(axes) == 0:
        raise ValueError("axes must contain at least one rotation name, e.g. ('ry',).")
    result = []
    for axis in axes:
        if not isinstance(axis, str):
            raise TypeError(f"axes entries must be strings, got {type(axis).__name__} {axis!r}.")
        if axis.lower() not in _AXES:
            raise ValueError(f"Unknown rotation axis {axis!r}; allowed axes are {_AXES}.")
        result.append(axis.lower())
    return tuple(result)


def _check_circuit(circuit: object) -> None:
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(f"circuit must be a QuantumCircuit, got {type(circuit).__name__}.")


def _check_block_args(
    circuit: Any,
    params: Iterable[Any],
    n_angles: int,
    first: object,
    second: object,
    names: tuple[str, str],
) -> tuple[list[Any], int, int]:
    """Validate the arguments shared by :func:`conv_block` and :func:`pool_block`."""
    _check_circuit(circuit)
    if isinstance(params, str) or not isinstance(params, Iterable):
        raise TypeError(
            f"params must be a sequence of {n_angles} angles, got {type(params).__name__}."
        )
    angles = list(params)
    if len(angles) != n_angles:
        raise ValueError(f"params must contain exactly {n_angles} angles, got {len(angles)}.")
    for angle in angles:
        if isinstance(angle, bool) or not isinstance(angle, (ParameterExpression, Real)):
            raise TypeError(
                f"each angle must be a Parameter or a real number, got {type(angle).__name__}."
            )
    n = circuit.num_qubits
    qubits = []
    for value, name in zip((first, second), names, strict=True):
        index = _check_int(value, name, 0)
        if index >= n:
            raise ValueError(f"{name}={index} is out of range for a circuit with {n} qubits.")
        qubits.append(index)
    if qubits[0] == qubits[1]:
        raise ValueError(f"{names[0]} and {names[1]} must be different qubits, got {qubits[0]}.")
    return angles, qubits[0], qubits[1]


# --------------------------------------------------------------------------------------------
# feature map
# --------------------------------------------------------------------------------------------


def angle_feature_map(
    n_qubits: int,
    n_features: int | None = None,
    *,
    axes: Sequence[str] = ("ry",),
    parameter_prefix: str = "x",
) -> QuantumCircuit:
    """Angle-encoding feature map.

    Feature ``j`` is encoded on qubit ``j % n_qubits`` by the rotation
    ``axes[j // n_qubits]`` with angle ``x[j]``. When ``n_features < n_qubits`` the remaining
    qubits repeat the features cyclically (qubit ``q`` encodes feature ``q % n_features`` with
    ``axes[0]``), so every qubit carries data.

    Parameters
    ----------
    n_qubits : int
        Number of qubits, at least 1.
    n_features : int or None, default=None
        Number of features; ``None`` means ``n_qubits``. At most ``len(axes) * n_qubits``.
    axes : sequence of {"rx", "ry", "rz"}, default=("ry",)
        Rotation used for each block of ``n_qubits`` features. A single string is treated as a
        one-element sequence. Note that an ``rz`` acting directly on ``|0>`` only adds a phase,
        so ``"rz"`` is only useful after another axis, e.g. ``("ry", "rz")``.
    parameter_prefix : str, default="x"
        Name of the :class:`~qiskit.circuit.ParameterVector` holding the features.

    Returns
    -------
    QuantumCircuit
        Circuit whose parameters are exactly the ``n_features`` elements of the vector.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``n_qubits < 1``, ``n_features < 1``, an axis is unknown, or there are more features
        than ``len(axes) * n_qubits``.

    Examples
    --------
    >>> qc = angle_feature_map(3, 2)
    >>> [inst.operation.name for inst in qc.data]
    ['ry', 'ry', 'ry']
    >>> qc.num_parameters
    2
    """
    n_qubits = _check_int(n_qubits, "n_qubits", 1)
    n_features = n_qubits if n_features is None else _check_int(n_features, "n_features", 1)
    axes = _check_axes(axes)
    parameter_prefix = _check_prefix(parameter_prefix, "parameter_prefix")
    capacity = len(axes) * n_qubits
    if n_features > capacity:
        raise ValueError(
            f"n_features={n_features} is too many for n_qubits={n_qubits} with axes={axes} "
            f"(capacity {capacity}); add rotation axes, e.g. axes=('ry', 'rz'), or use more "
            "qubits."
        )
    features = ParameterVector(parameter_prefix, n_features)
    circuit = QuantumCircuit(n_qubits, name="angle_feature_map")
    if n_features < n_qubits:
        for qubit in range(n_qubits):
            getattr(circuit, axes[0])(features[qubit % n_features], qubit)
    else:
        for j in range(n_features):
            getattr(circuit, axes[j // n_qubits])(features[j], j % n_qubits)
    return circuit


# --------------------------------------------------------------------------------------------
# QCNN building blocks
# --------------------------------------------------------------------------------------------


def conv_block(
    circuit: QuantumCircuit, params: Iterable[ParameterExpression | float], a: int, b: int
) -> QuantumCircuit:
    """Append the three-parameter two-qubit convolution block to ``circuit`` in place.

    The gate sequence is ``rz(-pi/2, b); cx(b, a); rz(t0, a); ry(t1, b); cx(a, b);
    ry(t2, b); cx(b, a); rz(pi/2, a)``. With ``t0 = t1 = t2 = 0`` it equals a SWAP of ``a`` and
    ``b``.

    Parameters
    ----------
    circuit : QuantumCircuit
        Circuit to append to.
    params : iterable of three Parameter or float
        Angles ``(t0, t1, t2)``. Use bare parameters to keep the parameter-shift rule exact.
    a, b : int
        Distinct qubit indices.

    Returns
    -------
    QuantumCircuit
        ``circuit`` itself, for chaining.

    Examples
    --------
    >>> from qiskit.circuit import ParameterVector, QuantumCircuit
    >>> qc = conv_block(QuantumCircuit(2), ParameterVector("t", 3), 0, 1)
    >>> qc.count_ops()["cx"]
    3
    """
    (t0, t1, t2), a, b = _check_block_args(circuit, params, 3, a, b, ("a", "b"))
    circuit.rz(-pi / 2, b)
    circuit.cx(b, a)
    circuit.rz(t0, a)
    circuit.ry(t1, b)
    circuit.cx(a, b)
    circuit.ry(t2, b)
    circuit.cx(b, a)
    circuit.rz(pi / 2, a)
    return circuit


def pool_block(
    circuit: QuantumCircuit, params: Iterable[ParameterExpression | float], source: int, sink: int
) -> QuantumCircuit:
    """Append the two-parameter pooling block to ``circuit`` in place.

    The gate sequence is ``rz(-pi/2, sink); cx(sink, source); ry(t0, sink); cx(source, sink);
    ry(t1, sink)``. Afterwards only ``sink`` is meant to be used; the source is discarded.

    Parameters
    ----------
    circuit : QuantumCircuit
        Circuit to append to.
    params : iterable of two Parameter or float
        Angles ``(t0, t1)``.
    source, sink : int
        Distinct qubit indices; ``source`` is dropped, ``sink`` is kept.

    Returns
    -------
    QuantumCircuit
        ``circuit`` itself, for chaining.

    Examples
    --------
    >>> from qiskit.circuit import ParameterVector, QuantumCircuit
    >>> qc = pool_block(QuantumCircuit(2), ParameterVector("p", 2), 0, 1)
    >>> len(qc.data)
    5
    """
    (t0, t1), source, sink = _check_block_args(circuit, params, 2, source, sink, ("source", "sink"))
    circuit.rz(-pi / 2, sink)
    circuit.cx(sink, source)
    circuit.ry(t0, sink)
    circuit.cx(source, sink)
    circuit.ry(t1, sink)
    return circuit


def _conv_pairs(active: Sequence[int]) -> list[tuple[int, int]]:
    """Return the convolution pairs for one layer: even pairs, odd pairs, wrap pair."""
    m = len(active)
    pairs = [(active[i], active[i + 1]) for i in range(0, m - 1, 2)]
    pairs += [(active[i], active[i + 1]) for i in range(1, m - 1, 2)]
    if m > 2:
        pairs.append((active[-1], active[0]))
    return pairs


def _pool_pairs(active: Sequence[int]) -> tuple[list[tuple[int, int]], list[int]]:
    """Return the ``(source, sink)`` pairs and the active qubits that survive pooling."""
    m = len(active)
    pairs = [(active[i], active[i + 1]) for i in range(0, m - 1, 2)]
    survivors = list(active[1::2])
    if m % 2 == 1:
        survivors.append(active[-1])
    return pairs, survivors


def _max_depth(n_qubits: int) -> int:
    """Return the number of levels that pool ``n_qubits`` down to one: ``ceil(log2(n))``."""
    levels, m = 0, n_qubits
    while m > 1:
        m = (m + 1) // 2
        levels += 1
    return levels


def qcnn_ansatz(
    n_qubits: int,
    *,
    depth: int | None = None,
    conv_reps: int = 1,
    share_weights: bool = True,
    parameter_prefix: str = "w",
) -> QuantumCircuit:
    """Quantum convolutional neural network ansatz for any number of qubits.

    See the module docstring for the exact layout, the parameter-count formula and the
    parameter order.

    Parameters
    ----------
    n_qubits : int
        Number of qubits, at least 2.
    depth : int or None, default=None
        Number of levels (convolution layers plus one pooling layer each). ``None`` pools until
        one qubit is active, which takes ``ceil(log2(n_qubits))`` levels; larger values raise.
    conv_reps : int, default=1
        Convolution layers per level, at least 1; each repetition has its own parameters.
    share_weights : bool, default=True
        If True, all blocks of one layer share one parameter set (3 for convolution, 2 for
        pooling); otherwise each block has its own.
    parameter_prefix : str, default="w"
        Name of the weight :class:`~qiskit.circuit.ParameterVector`.

    Returns
    -------
    QuantumCircuit
        The ansatz. ``circuit.metadata`` holds ``"readout_qubits"`` (the active qubits after the
        last level, ascending), ``"depth"``, ``"conv_reps"`` and ``"share_weights"``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``n_qubits < 2``, ``conv_reps < 1``, ``depth < 1`` or ``depth`` exceeds the maximum.

    Examples
    --------
    >>> qc = qcnn_ansatz(4)
    >>> qc.metadata["readout_qubits"], qc.num_parameters
    ([3], 10)
    >>> qcnn_ansatz(5, share_weights=False).num_parameters
    35
    """
    n_qubits = _check_int(n_qubits, "n_qubits", 2)
    conv_reps = _check_int(conv_reps, "conv_reps", 1)
    if not isinstance(share_weights, bool):
        raise TypeError(f"share_weights must be a bool, got {type(share_weights).__name__}.")
    parameter_prefix = _check_prefix(parameter_prefix, "parameter_prefix")
    max_depth = _max_depth(n_qubits)
    if depth is None:
        depth = max_depth
    else:
        depth = _check_int(depth, "depth", 1)
        if depth > max_depth:
            raise ValueError(
                f"depth={depth} is larger than the maximum of {max_depth} for "
                f"n_qubits={n_qubits} (each level halves the active qubits, rounding up); use "
                "depth=None to pool down to a single qubit."
            )

    # Plan the layers first so that the parameter vector can be sized exactly.
    layers: list[tuple[str, list[tuple[int, int]]]] = []
    active = list(range(n_qubits))
    for _ in range(depth):
        conv = _conv_pairs(active)
        layers.extend(("conv", conv) for _ in range(conv_reps))
        pool, active = _pool_pairs(active)
        layers.append(("pool", pool))

    sizes = {"conv": 3, "pool": 2}
    n_params = sum(sizes[kind] * (1 if share_weights else len(pairs)) for kind, pairs in layers)
    weights = ParameterVector(parameter_prefix, n_params)
    circuit = QuantumCircuit(n_qubits, name="qcnn_ansatz")
    offset = 0
    for kind, pairs in layers:
        block = conv_block if kind == "conv" else pool_block
        k = sizes[kind]
        for first, second in pairs:
            block(circuit, weights[offset : offset + k], first, second)
            if not share_weights:
                offset += k
        if share_weights:
            offset += k
    circuit.metadata = {
        "readout_qubits": sorted(active),
        "depth": depth,
        "conv_reps": conv_reps,
        "share_weights": share_weights,
    }
    return circuit


# --------------------------------------------------------------------------------------------
# hardware-efficient ansatz
# --------------------------------------------------------------------------------------------

_ENTANGLEMENTS = ("linear", "ring", "full")


def _entangler_pairs(n_qubits: int, entanglement: str) -> list[tuple[int, int]]:
    """Return the CZ pairs of one entangling layer."""
    if entanglement == "full":
        return [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
    pairs = [(i, i + 1) for i in range(n_qubits - 1)]
    if entanglement == "ring" and n_qubits > 2:
        pairs.append((n_qubits - 1, 0))
    return pairs


def hardware_efficient_ansatz(
    n_qubits: int,
    *,
    depth: int = 2,
    rotations: Sequence[str] = ("ry", "rz"),
    entanglement: str = "linear",
    parameter_prefix: str = "w",
) -> QuantumCircuit:
    """Hardware-efficient ansatz: layers of single-qubit rotations and ``cz`` entanglers.

    One *block* is a rotation layer (for each qubit in ascending order, each axis of
    ``rotations`` in order) followed by an entangling layer of ``cz`` gates. The circuit is
    ``depth`` blocks and then a final rotation layer, so it has
    ``(depth + 1) * n_qubits * len(rotations)`` parameters, all in one
    :class:`~qiskit.circuit.ParameterVector` named ``parameter_prefix`` and allocated in circuit
    order (block by block, qubit by qubit, axis by axis). That order equals the sorted order of
    ``circuit.parameters``. Every parameterised gate is a bare-parameter rotation, so the
    parameter-shift rule is exact.

    The entangler is ``cz`` rather than ``cx``: it is symmetric in its two qubits (no direction
    to choose), diagonal (the built-in simulator applies it as a phase) and native or one
    single-qubit gate away on most hardware. Entangling pairs are ``(i, i + 1)`` for
    ``"linear"``, the same plus ``(n - 1, 0)`` for ``"ring"`` (only when ``n > 2``, otherwise it
    would repeat a pair) and every pair ``i < j`` for ``"full"``.

    The default readout (``metadata["readout_qubits"]``) is every qubit: the mean of ``Z``.
    Unlike the QCNN, which funnels information to a few qubits by pooling, nothing here singles
    out a qubit, so the mean over all of them is symmetric, depends on every weight of the last
    rotation layer and stays in ``[-1, 1]``.

    Parameters
    ----------
    n_qubits : int
        Number of qubits, at least 1 (with one qubit there are no entanglers).
    depth : int, default=2
        Number of rotation-plus-entangler blocks, at least 1.
    rotations : sequence of {"rx", "ry", "rz"}, default=("ry", "rz")
        Rotation axes of each rotation layer. A single string is a one-element sequence.
    entanglement : {"linear", "ring", "full"}, default="linear"
        Entangling pattern.
    parameter_prefix : str, default="w"
        Name of the weight :class:`~qiskit.circuit.ParameterVector`.

    Returns
    -------
    QuantumCircuit
        The ansatz. ``circuit.metadata`` holds ``"readout_qubits"`` (all qubits), ``"depth"``,
        ``"rotations"``, ``"entanglement"`` and ``"segments"``: the instruction index at which
        each block starts (the final rotation layer belongs to the last block). Data
        re-uploading applies the feature map at the start of segments.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``n_qubits < 1``, ``depth < 1``, or a rotation or ``entanglement`` is unknown.

    Examples
    --------
    >>> qc = hardware_efficient_ansatz(3, depth=2)
    >>> qc.num_parameters, qc.count_ops()["cz"]
    (18, 4)
    """
    n_qubits = _check_int(n_qubits, "n_qubits", 1)
    depth = _check_int(depth, "depth", 1)
    axes = _check_axes(rotations)
    parameter_prefix = _check_prefix(parameter_prefix, "parameter_prefix")
    if not isinstance(entanglement, str):
        raise TypeError(f"entanglement must be a string, got {type(entanglement).__name__}.")
    if entanglement not in _ENTANGLEMENTS:
        raise ValueError(
            f"Unknown entanglement {entanglement!r}; allowed values are {_ENTANGLEMENTS}."
        )
    weights = ParameterVector(parameter_prefix, (depth + 1) * n_qubits * len(axes))
    circuit = QuantumCircuit(n_qubits, name="hardware_efficient_ansatz")
    pairs = _entangler_pairs(n_qubits, entanglement)
    segments = []
    offset = 0

    def rotation_layer() -> None:
        nonlocal offset
        for qubit in range(n_qubits):
            for axis in axes:
                getattr(circuit, axis)(weights[offset], qubit)
                offset += 1

    for _ in range(depth):
        segments.append(len(circuit.data))
        rotation_layer()
        for a, b in pairs:
            circuit.cz(a, b)
    rotation_layer()
    circuit.metadata = {
        "readout_qubits": list(range(n_qubits)),
        "depth": depth,
        "rotations": axes,
        "entanglement": entanglement,
        "segments": segments,
    }
    return circuit


# --------------------------------------------------------------------------------------------
# derived-feature maps (ZZ and IQP)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PairwiseProducts:
    """Derived feature parameters: the features followed by one product per qubit pair.

    A feature map whose gate angles are not affine in a single feature (the ZZ and IQP maps)
    declares its derived parameters by putting an instance of this class, or any picklable
    callable with the same signature, in ``circuit.metadata["feature_transform"]``. Learners
    call it on the scaled feature angles before binding them to the circuit, when fitting and
    when predicting, so every gate angle stays affine in one circuit parameter.

    Parameters
    ----------
    n_features : int
        Number of input features (columns of the argument).
    pairs : tuple of (int, int)
        Feature index pairs ``(i, j)``, one derived parameter each, in order.
    kind : {"zz", "iqp"}, default="zz"
        ``"zz"`` computes ``(pi - x_i) * (pi - x_j)`` and ``"iqp"`` computes ``x_i * x_j``.

    Examples
    --------
    >>> import numpy as np
    >>> PairwiseProducts(2, ((0, 1),), "iqp")(np.array([[2.0, 3.0]])).tolist()
    [[2.0, 3.0, 6.0]]
    """

    n_features: int
    pairs: tuple[tuple[int, int], ...]
    kind: str = "zz"

    def __call__(self, angles: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map ``(n, n_features)`` angles to ``(n, n_features + len(pairs))`` parameter values."""
        angles = np.asarray(angles, dtype=np.float64)
        out = np.empty((angles.shape[0], self.n_features + len(self.pairs)), dtype=np.float64)
        out[:, : self.n_features] = angles
        for k, (i, j) in enumerate(self.pairs):
            if self.kind == "zz":
                out[:, self.n_features + k] = (pi - angles[:, i]) * (pi - angles[:, j])
            else:
                out[:, self.n_features + k] = angles[:, i] * angles[:, j]
        return out


def _pairwise_map(
    name: str,
    kind: str,
    n_qubits: int,
    n_features: int | None,
    reps: int,
    entanglement: str,
    parameter_prefix: str,
) -> QuantumCircuit:
    """Shared builder of the ZZ and IQP maps (see :func:`zz_feature_map`)."""
    n_qubits = _check_int(n_qubits, "n_qubits", 1)
    n_features = n_qubits if n_features is None else _check_int(n_features, "n_features", 1)
    reps = _check_int(reps, "reps", 1)
    parameter_prefix = _check_prefix(parameter_prefix, "parameter_prefix")
    if not isinstance(entanglement, str):
        raise TypeError(f"entanglement must be a string, got {type(entanglement).__name__}.")
    if entanglement not in _ENTANGLEMENTS:
        raise ValueError(
            f"Unknown entanglement {entanglement!r}; allowed values are {_ENTANGLEMENTS}."
        )
    if n_features > n_qubits:
        raise ValueError(
            f"n_features={n_features} is too many for the {name!r} feature map on "
            f"n_qubits={n_qubits}: it encodes one feature per qubit. Use more qubits or select "
            "features first."
        )
    pairs = tuple(_entangler_pairs(n_features, entanglement))
    params = ParameterVector(parameter_prefix, n_features + len(pairs))
    circuit = QuantumCircuit(n_qubits, name=name)
    scale = 2.0 if kind == "zz" else 1.0
    for _ in range(reps):
        for q in range(n_features):
            circuit.h(q)
            circuit.p(scale * params[q], q)
        for k, (i, j) in enumerate(pairs):
            circuit.cx(i, j)
            circuit.p(scale * params[n_features + k], j)
            circuit.cx(i, j)
    circuit.metadata = {
        "feature_transform": PairwiseProducts(n_features, pairs, kind),
        "reps": reps,
        "entanglement": entanglement,
    }
    return circuit


def zz_feature_map(
    n_qubits: int,
    n_features: int | None = None,
    *,
    reps: int = 2,
    entanglement: str = "full",
    parameter_prefix: str = "x",
) -> QuantumCircuit:
    """ZZ feature map of Havlicek et al. (2019), as in Qiskit's ``zz_feature_map``.

    Each of ``reps`` repetitions applies ``H`` and ``P(2 * x_i)`` on every feature qubit, then
    for each entangling pair ``(i, j)`` the gates ``CX(i, j)``, ``P(2 * z_ij)`` on ``j`` and
    ``CX(i, j)``, where ``z_ij = (pi - x_i) * (pi - x_j)``. With the same input values this is
    Qiskit's ``zz_feature_map(n_qubits, reps=reps, entanglement=entanglement)`` (Qiskit's
    default data map; its entanglement ``"circular"`` is ``"ring"`` here). The only difference
    is how the parameters are held: the product ``z_ij`` is a circuit parameter computed
    *before* the circuit, because the built-in simulator needs every angle to be affine in one
    parameter. The parameters are one :class:`~qiskit.circuit.ParameterVector`: the
    ``n_features`` inputs ``x[0..n_features-1]`` and then the ``z_ij`` in pair order, each
    reused in every repetition. ``circuit.metadata["feature_transform"]`` is a
    :class:`PairwiseProducts` that computes all of them from the features; learners apply it
    automatically. Feature ``i`` lives on qubit ``i``; qubits at or beyond ``n_features`` stay
    in ``|0>``.

    With ``input_scaling="minmax"`` a learner passes features in ``[0, pi]``, so ``pi - x_i``
    is also in ``[0, pi]``.

    Parameters
    ----------
    n_qubits : int
        Number of qubits, at least 1.
    n_features : int or None, default=None
        Number of features, at most ``n_qubits``; ``None`` means ``n_qubits``.
    reps : int, default=2
        Repetitions of the encoding block, at least 1.
    entanglement : {"linear", "ring", "full"}, default="full"
        Which feature pairs get a ZZ interaction. ``"full"`` is Qiskit's default.
    parameter_prefix : str, default="x"
        Name of the :class:`~qiskit.circuit.ParameterVector`.

    Returns
    -------
    QuantumCircuit
        Circuit with ``n_features + n_pairs`` parameters.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``n_qubits < 1``, ``reps < 1``, ``entanglement`` is unknown or there are more
        features than qubits.

    Examples
    --------
    >>> qc = zz_feature_map(3, reps=1, entanglement="linear")
    >>> qc.num_parameters, qc.count_ops()["cx"]
    (5, 4)
    """
    return _pairwise_map(
        "zz_feature_map", "zz", n_qubits, n_features, reps, entanglement, parameter_prefix
    )


def iqp_feature_map(
    n_qubits: int,
    n_features: int | None = None,
    *,
    reps: int = 1,
    entanglement: str = "full",
    parameter_prefix: str = "x",
) -> QuantumCircuit:
    """IQP-style feature map: ``H`` then diagonal ``Z`` and ``ZZ`` phases (Havlicek et al.).

    Each of ``reps`` repetitions applies ``H`` and ``P(x_i)`` on every feature qubit, then for
    each entangling pair ``(i, j)`` the gates ``CX(i, j)``, ``P(x_i * x_j)`` on ``j`` and
    ``CX(i, j)``. A repetition is ``D(x) H^{n}`` with the diagonal
    ``D(x) = exp(i * sum_i x_i (1 - Z_i) / 2 + i * sum_(i,j) x_i x_j (1 - Z_i Z_j) / 2)`` on the
    feature qubits: angles ``x_i`` and ``x_i * x_j``, where the ZZ map uses ``2 x_i`` and
    ``2 (pi - x_i) (pi - x_j)``. Qiskit's ``IQP`` circuit is a different object (built from a
    fixed integer matrix), so there is no Qiskit counterpart to compare with. As in
    :func:`zz_feature_map`, the products are parameters computed before the circuit by
    ``circuit.metadata["feature_transform"]`` (a :class:`PairwiseProducts` of kind ``"iqp"``);
    the parameters are ``x[0..n_features-1]`` followed by the products in pair order.

    Parameters
    ----------
    n_qubits : int
        Number of qubits, at least 1.
    n_features : int or None, default=None
        Number of features, at most ``n_qubits``; ``None`` means ``n_qubits``.
    reps : int, default=1
        Repetitions of the encoding block, at least 1.
    entanglement : {"linear", "ring", "full"}, default="full"
        Which feature pairs get a ZZ phase.
    parameter_prefix : str, default="x"
        Name of the :class:`~qiskit.circuit.ParameterVector`.

    Returns
    -------
    QuantumCircuit
        Circuit with ``n_features + n_pairs`` parameters.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``n_qubits < 1``, ``reps < 1``, ``entanglement`` is unknown or there are more
        features than qubits.

    Examples
    --------
    >>> qc = iqp_feature_map(3, entanglement="linear")
    >>> qc.num_parameters, qc.count_ops()["h"]
    (5, 3)
    """
    return _pairwise_map(
        "iqp_feature_map", "iqp", n_qubits, n_features, reps, entanglement, parameter_prefix
    )


# --------------------------------------------------------------------------------------------
# observables and composition
# --------------------------------------------------------------------------------------------


def readout_observable(n_qubits: int, qubits: Sequence[int]) -> SparsePauliOp:
    """Mean of Pauli ``Z`` over ``qubits``.

    Parameters
    ----------
    n_qubits : int
        Total number of qubits of the circuit, at least 1.
    qubits : sequence of int
        Distinct qubit indices in ``range(n_qubits)``; must not be empty.

    Returns
    -------
    SparsePauliOp
        ``(1 / k) * sum_q Z_q`` with ``k = len(qubits)``; its expectation lies in ``[-1, 1]``.

    Examples
    --------
    >>> readout_observable(3, [2]).to_list()
    [('ZII', (1+0j))]
    """
    n_qubits = _check_int(n_qubits, "n_qubits", 1)
    given: object = qubits
    if isinstance(given, str) or not isinstance(given, Sequence):
        raise TypeError(f"qubits must be a sequence of ints, got {type(given).__name__}.")
    if len(given) == 0:
        raise ValueError("qubits must contain at least one qubit index.")
    indices = [_check_int(q, "qubit index", 0) for q in given]
    if max(indices) >= n_qubits:
        raise ValueError(f"qubit index {max(indices)} is out of range for n_qubits={n_qubits}.")
    if len(set(indices)) != len(indices):
        raise ValueError(f"qubits must be distinct, got {list(qubits)}.")
    weight = 1.0 / len(indices)
    return SparsePauliOp.from_sparse_list([("Z", [q], weight) for q in indices], n_qubits)


def build_qcnn(
    n_qubits: int,
    n_features: int | None = None,
    *,
    axes: Sequence[str] = ("ry",),
    depth: int | None = None,
    conv_reps: int = 1,
    share_weights: bool = True,
    feature_prefix: str = "x",
    weight_prefix: str = "w",
) -> tuple[QuantumCircuit, ParameterVector, list[Parameter], SparsePauliOp]:
    """Compose the angle feature map and the QCNN ansatz with its readout observable.

    Parameters
    ----------
    n_qubits : int
        Number of qubits, at least 2.
    n_features : int or None, default=None
        Number of features (``None`` means ``n_qubits``); see :func:`angle_feature_map`.
    axes : sequence of str, default=("ry",)
        Feature-map rotation axes.
    depth, conv_reps, share_weights :
        Passed to :func:`qcnn_ansatz`.
    feature_prefix, weight_prefix : str, default="x", "w"
        Distinct names of the feature and weight parameter vectors.

    Returns
    -------
    circuit : QuantumCircuit
        Feature map followed by the ansatz; its metadata is the ansatz metadata. Its parameters
        are exactly the features and the weights.
    features : ParameterVector
        Feature parameters in feature order.
    weights : list of Parameter
        Weight parameters in the documented allocation order (``w[0], w[1], ...``).
    observable : SparsePauliOp
        Mean ``Z`` on ``circuit.metadata["readout_qubits"]``.

    Examples
    --------
    >>> qc, x, w, obs = build_qcnn(4, 3)
    >>> len(x), len(w), obs.num_qubits
    (3, 10, 4)
    """
    feature_prefix = _check_prefix(feature_prefix, "feature_prefix")
    weight_prefix = _check_prefix(weight_prefix, "weight_prefix")
    if feature_prefix == weight_prefix:
        raise ValueError(
            f"feature_prefix and weight_prefix must differ, both are {feature_prefix!r}."
        )
    ansatz = qcnn_ansatz(
        n_qubits,
        depth=depth,
        conv_reps=conv_reps,
        share_weights=share_weights,
        parameter_prefix=weight_prefix,
    )
    feature_map = angle_feature_map(
        n_qubits, n_features, axes=axes, parameter_prefix=feature_prefix
    )
    features = feature_map.parameters[0].vector
    weights = list(ansatz.parameters)
    circuit = QuantumCircuit(n_qubits, name="qcnn")
    circuit.compose(feature_map, inplace=True)
    circuit.compose(ansatz, inplace=True)
    circuit.metadata = dict(ansatz.metadata)
    observable = readout_observable(n_qubits, circuit.metadata["readout_qubits"])
    return circuit, features, weights, observable


# --------------------------------------------------------------------------------------------
# registries
# --------------------------------------------------------------------------------------------

_FEATURE_MAPS: dict[str, Callable[..., QuantumCircuit]] = {
    "angle": angle_feature_map,
    "zz": zz_feature_map,
    "iqp": iqp_feature_map,
}
_ANSATZE: dict[str, Callable[..., QuantumCircuit]] = {
    "qcnn": qcnn_ansatz,
    "hardware_efficient": hardware_efficient_ansatz,
}
_BUILTIN_FEATURE_MAPS = frozenset(_FEATURE_MAPS)
_BUILTIN_ANSATZE = frozenset(_ANSATZE)


def _resolve(
    value: object, registry: dict[str, Callable[..., QuantumCircuit]], kind: str, signature: str
) -> Callable[..., QuantumCircuit]:
    if isinstance(value, str):
        key = value.strip().lower()
        if key in registry:
            return registry[key]
        names = ", ".join(repr(name) for name in sorted(registry))
        raise ValueError(
            f"Unknown {kind} {value!r}. Available names: {names}; or pass a callable {signature}."
        )
    if callable(value):
        return value
    raise TypeError(f"{kind} must be a name or a callable {signature}, got {type(value).__name__}.")


def get_feature_map(
    name_or_callable: str | Callable[..., QuantumCircuit],
) -> Callable[..., QuantumCircuit]:
    """Resolve a feature-map name or callable.

    Parameters
    ----------
    name_or_callable : str or callable
        ``"angle"``, ``"zz"`` or ``"iqp"`` (case-insensitive), a name added with
        :func:`register_feature_map`, or a callable
        ``(n_qubits, n_features) -> QuantumCircuit`` which is returned unchanged.

    Returns
    -------
    callable
        A feature-map factory.

    Raises
    ------
    ValueError
        For an unknown name.
    TypeError
        For anything that is neither a string nor callable.

    Examples
    --------
    >>> get_feature_map("angle") is angle_feature_map
    True
    """
    return _resolve(
        name_or_callable,
        _FEATURE_MAPS,
        "feature map",
        "(n_qubits, n_features) -> QuantumCircuit",
    )


def get_ansatz(
    name_or_callable: str | Callable[..., QuantumCircuit],
) -> Callable[..., QuantumCircuit]:
    """Resolve an ansatz name or callable.

    Parameters
    ----------
    name_or_callable : str or callable
        ``"qcnn"`` or ``"hardware_efficient"`` (case-insensitive), a name added with
        :func:`register_ansatz`, or a callable
        ``(n_qubits) -> QuantumCircuit`` which is returned unchanged.

    Returns
    -------
    callable
        An ansatz factory.

    Raises
    ------
    ValueError
        For an unknown name.
    TypeError
        For anything that is neither a string nor callable.

    Examples
    --------
    >>> get_ansatz("QCNN") is qcnn_ansatz
    True
    """
    return _resolve(name_or_callable, _ANSATZE, "ansatz", "(n_qubits) -> QuantumCircuit")


def _register(
    name: object,
    factory: object,
    registry: dict[str, Callable[..., QuantumCircuit]],
    builtins: frozenset[str],
    kind: str,
    overwrite: object,
) -> None:
    if not isinstance(name, str) or not name.strip():
        raise TypeError(f"name must be a non-empty string, got {name!r}.")
    if not callable(factory):
        raise TypeError(f"factory must be callable, got {type(factory).__name__}.")
    if not isinstance(overwrite, bool):
        raise TypeError(f"overwrite must be a bool, got {type(overwrite).__name__}.")
    key = name.strip().lower()
    if key in builtins:
        raise ValueError(f"{key!r} is a built-in {kind} and cannot be replaced; pick another name.")
    if key in registry and not overwrite:
        raise ValueError(
            f"The {kind} name {key!r} is already registered; pass overwrite=True to replace it."
        )
    registry[key] = factory


def register_feature_map(
    name: str, factory: Callable[..., QuantumCircuit], *, overwrite: bool = False
) -> None:
    """Register a feature-map factory under ``name`` so that ``feature_map=name`` finds it.

    Parameters
    ----------
    name : str
        Registry key; stripped and lower-cased, like the built-in names.
    factory : callable
        ``factory(n_qubits, n_features) -> QuantumCircuit`` on ``n_qubits`` qubits whose
        parameters are exactly the ``n_features`` features (their sorted order is the feature
        order, as for a :class:`~qiskit.circuit.ParameterVector`). For the built-in simulator
        every angle must be affine in one parameter, so compute products of features before
        the circuit: put a picklable callable mapping the ``(n, n_features)`` scaled angles to
        the ``(n, n_parameters)`` parameter values in ``circuit.metadata["feature_transform"]``
        (see :class:`PairwiseProducts` and :func:`zz_feature_map`).
    overwrite : bool, default=False
        Replace an earlier registration of ``name``. Built-in names can never be replaced.

    Raises
    ------
    ValueError
        If ``name`` is built in, or already registered and ``overwrite`` is False.
    TypeError
        If ``name`` is not a string or ``factory`` is not callable.

    Notes
    -----
    The registry lives in the process. A saved or pickled learner stores the name only, so
    register the same factory again before loading it.

    Examples
    --------
    >>> register_feature_map("my_angle", angle_feature_map, overwrite=True)
    >>> get_feature_map("my_angle") is angle_feature_map
    True
    """
    _register(name, factory, _FEATURE_MAPS, _BUILTIN_FEATURE_MAPS, "feature map", overwrite)


def register_ansatz(
    name: str, factory: Callable[..., QuantumCircuit], *, overwrite: bool = False
) -> None:
    """Register an ansatz factory under ``name`` so that ``ansatz=name`` finds it.

    Parameters
    ----------
    name : str
        Registry key; stripped and lower-cased, like the built-in names.
    factory : callable
        ``factory(n_qubits) -> QuantumCircuit`` on ``n_qubits`` qubits whose parameters are the
        weights and whose names differ from the feature map's. Optional ``metadata`` keys:
        ``"readout_qubits"`` (the default observable is the mean ``Z`` on them; all qubits
        otherwise) and ``"segments"`` (ascending instruction indices where re-uploading may
        apply the feature map; see :func:`hardware_efficient_ansatz`).
    overwrite : bool, default=False
        Replace an earlier registration of ``name``. Built-in names can never be replaced.

    Raises
    ------
    ValueError
        If ``name`` is built in, or already registered and ``overwrite`` is False.
    TypeError
        If ``name`` is not a string or ``factory`` is not callable.

    Notes
    -----
    The registry lives in the process. A saved or pickled learner stores the name only, so
    register the same factory again before loading it.

    Examples
    --------
    >>> register_ansatz("my_ansatz", hardware_efficient_ansatz, overwrite=True)
    >>> get_ansatz("my_ansatz") is hardware_efficient_ansatz
    True
    """
    _register(name, factory, _ANSATZE, _BUILTIN_ANSATZE, "ansatz", overwrite)


def _compose_with_reuploading(
    feature_map: QuantumCircuit, ansatz: QuantumCircuit, reuploading: int
) -> QuantumCircuit:
    """Return the feature map and the ansatz, the map re-applied before the first segments.

    ``reuploading=1`` is the plain composition (map, then ansatz). Otherwise the ansatz needs
    ``metadata["segments"]``; the map is applied before each of the first ``reuploading``
    segments, always with the same feature parameters.
    """
    circuit = QuantumCircuit(ansatz.num_qubits, name="qcnn_regressor")
    if reuploading == 1:
        circuit.compose(feature_map, inplace=True)
        circuit.compose(ansatz, inplace=True)
        circuit.metadata = dict(ansatz.metadata or {})
        return circuit
    metadata = dict(ansatz.metadata or {})
    segments = metadata.pop("segments", None)
    if not segments:
        raise ValueError(
            f"reuploading={reuploading} needs an ansatz that marks where the feature map may be "
            "re-applied (metadata['segments']); the 'hardware_efficient' ansatz does. The "
            "'qcnn' ansatz does not support re-uploading because its qubits are pooled away."
        )
    if reuploading > len(segments):
        raise ValueError(
            f"reuploading={reuploading} is larger than the {len(segments)} blocks (depth) of "
            "the ansatz; increase depth or lower reuploading."
        )
    bounds = [*segments, len(ansatz.data)]
    for index in range(len(segments)):
        if index < reuploading:
            circuit.compose(feature_map, inplace=True)
        for inst in ansatz.data[bounds[index] : bounds[index + 1]]:
            qubits = [circuit.qubits[ansatz.find_bit(q).index] for q in inst.qubits]
            circuit.append(inst.operation, qubits)
    metadata["reuploading"] = reuploading
    circuit.metadata = metadata
    return circuit
