"""Tests for qascade.circuits."""

from __future__ import annotations

import doctest
from math import ceil, log2, pi
from typing import Any

import numpy as np
import pytest
import qiskit
from packaging.version import Version
from qiskit.circuit import Parameter, ParameterVector, QuantumCircuit
from qiskit.circuit.library import SwapGate
from qiskit.quantum_info import Operator, Pauli, SparsePauliOp, Statevector, partial_trace

from qascade import circuits
from qascade.circuits import (
    angle_feature_map,
    build_qcnn,
    conv_block,
    get_ansatz,
    get_feature_map,
    hardware_efficient_ansatz,
    iqp_feature_map,
    pool_block,
    qcnn_ansatz,
    readout_observable,
    register_ansatz,
    register_feature_map,
    zz_feature_map,
)

# ------------------------------------------------------------------------------------------
# helpers: an instruction-level parser that is independent of the implementation
# ------------------------------------------------------------------------------------------


# Pauli.evolve can apply u gates from qiskit 2.3 on (2.2.3 raises QiskitError).
needs_pauli_evolve_u = pytest.mark.skipif(
    Version(qiskit.__version__) < Version("2.3.0"),
    reason="Pauli.evolve cannot apply u gates before qiskit 2.3",
)


def _ops(circuit: QuantumCircuit) -> list[tuple[str, tuple[int, ...], Any]]:
    out = []
    for inst in circuit.data:
        qubits = tuple(circuit.find_bit(q).index for q in inst.qubits)
        param = inst.operation.params[0] if inst.operation.params else None
        out.append((inst.operation.name, qubits, param))
    return out


def _is_fixed(param: Any, value: float) -> bool:
    return not isinstance(param, Parameter) and np.isclose(float(param), value)


def _parse_blocks(circuit: QuantumCircuit) -> list[dict[str, Any]]:
    """Split an ansatz into conv/pool blocks, checking every gate against the spec."""
    ops = _ops(circuit)
    active = set(range(circuit.num_qubits))
    blocks = []
    i = 0
    while i < len(ops):
        name, (b,), p = ops[i]
        assert name == "rz"
        assert _is_fixed(p, -pi / 2)
        assert ops[i + 1][:2] == ("cx", (b, ops[i + 1][1][1]))
        a = ops[i + 1][1][1]
        assert a in active, f"qubit {a} used after it was pooled away"
        assert b in active, f"qubit {b} used after it was pooled away"
        if ops[i + 2][:2] == ("rz", (a,)):  # convolution block
            params = (ops[i + 2][2], ops[i + 3][2], ops[i + 5][2])
            assert ops[i + 3][:2] == ("ry", (b,))
            assert ops[i + 4][:2] == ("cx", (a, b))
            assert ops[i + 5][:2] == ("ry", (b,))
            assert ops[i + 6][:2] == ("cx", (b, a))
            assert ops[i + 7][:2] == ("rz", (a,))
            assert _is_fixed(ops[i + 7][2], pi / 2)
            blocks.append(
                {"kind": "conv", "a": a, "b": b, "params": params, "n_active": len(active)}
            )
            i += 8
        else:  # pooling block
            params = (ops[i + 2][2], ops[i + 4][2])
            assert ops[i + 2][:2] == ("ry", (b,))
            assert ops[i + 3][:2] == ("cx", (a, b))
            assert ops[i + 4][:2] == ("ry", (b,))
            blocks.append({"kind": "pool", "source": a, "sink": b, "params": params})
            active.discard(a)
            i += 5
        for t in params:
            assert isinstance(t, Parameter)
    return blocks


def _expected_count(n: int, depth: int | None, reps: int, shared: bool) -> int:
    levels = ceil(log2(n)) if depth is None else depth
    if shared:
        return levels * (3 * reps + 2)
    total, m = 0, n
    for _ in range(levels):
        total += 3 * reps * (m if m >= 3 else 1) + 2 * (m // 2)
        m = (m + 1) // 2
    return total


def _expectation(
    circuit: QuantumCircuit,
    params: list[Parameter],
    values: np.ndarray,
    observable: SparsePauliOp,
) -> float:
    bound = circuit.assign_parameters(dict(zip(params, values, strict=True)))
    return float(Statevector(bound).expectation_value(observable).real)


# ------------------------------------------------------------------------------------------
# angle_feature_map
# ------------------------------------------------------------------------------------------


def test_feature_map_one_feature_per_qubit() -> None:
    qc = angle_feature_map(3)
    assert qc.num_parameters == 3
    assert [(n, q, p.name) for n, q, p in _ops(qc)] == [
        ("ry", (0,), "x[0]"),
        ("ry", (1,), "x[1]"),
        ("ry", (2,), "x[2]"),
    ]


def test_feature_map_cyclic_repeat_when_fewer_features() -> None:
    qc = angle_feature_map(5, 2, parameter_prefix="f")
    assert [(q, p.name) for _, q, p in _ops(qc)] == [
        ((0,), "f[0]"),
        ((1,), "f[1]"),
        ((2,), "f[0]"),
        ((3,), "f[1]"),
        ((4,), "f[0]"),
    ]
    assert [p.name for p in qc.parameters] == ["f[0]", "f[1]"]


def test_feature_map_multiple_axes() -> None:
    qc = angle_feature_map(2, 5, axes=["ry", "RZ", "rx"])
    assert [(n, q, p.name) for n, q, p in _ops(qc)] == [
        ("ry", (0,), "x[0]"),
        ("ry", (1,), "x[1]"),
        ("rz", (0,), "x[2]"),
        ("rz", (1,), "x[3]"),
        ("rx", (0,), "x[4]"),
    ]


def test_feature_map_single_string_axis_and_vector() -> None:
    qc = angle_feature_map(2, axes="rx")
    assert {n for n, _, _ in _ops(qc)} == {"rx"}
    vector = qc.parameters[0].vector
    assert isinstance(vector, ParameterVector)
    assert list(vector) == list(qc.parameters)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"n_qubits": 0}, ValueError, "n_qubits must be at least 1"),
        ({"n_qubits": 2.0}, TypeError, "n_qubits must be an integer"),
        ({"n_qubits": True}, TypeError, "n_qubits must be an integer"),
        ({"n_qubits": 2, "n_features": 0}, ValueError, "n_features must be at least 1"),
        ({"n_qubits": 2, "n_features": 3}, ValueError, "too many"),
        ({"n_qubits": 2, "n_features": 5, "axes": ("ry", "rz")}, ValueError, "capacity 4"),
        ({"n_qubits": 2, "axes": ("ry", "rot")}, ValueError, "Unknown rotation axis"),
        ({"n_qubits": 2, "axes": ()}, ValueError, "at least one"),
        ({"n_qubits": 2, "axes": 3}, TypeError, "sequence of rotation names"),
        ({"n_qubits": 2, "axes": ("ry", 1)}, TypeError, "axes entries must be strings"),
        ({"n_qubits": 2, "parameter_prefix": ""}, ValueError, "non-empty"),
        ({"n_qubits": 2, "parameter_prefix": 1}, TypeError, "must be a string"),
    ],
)
def test_feature_map_errors(kwargs: dict[str, Any], error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        angle_feature_map(**kwargs)


def test_feature_map_accepts_numpy_integers() -> None:
    qc = angle_feature_map(np.int64(3), np.int32(2))
    assert qc.num_qubits == 3
    assert qc.num_parameters == 2


# ------------------------------------------------------------------------------------------
# conv_block / pool_block
# ------------------------------------------------------------------------------------------


def test_conv_block_gate_sequence() -> None:
    t = ParameterVector("t", 3)
    qc = QuantumCircuit(3)
    assert conv_block(qc, t, 2, 0) is qc
    ops = _ops(qc)
    assert [(n, q) for n, q, _ in ops] == [
        ("rz", (0,)),
        ("cx", (0, 2)),
        ("rz", (2,)),
        ("ry", (0,)),
        ("cx", (2, 0)),
        ("ry", (0,)),
        ("cx", (0, 2)),
        ("rz", (2,)),
    ]
    assert np.isclose(float(ops[0][2]), -pi / 2)
    assert [ops[k][2] for k in (2, 3, 5)] == list(t)
    assert np.isclose(float(ops[7][2]), pi / 2)


def test_pool_block_gate_sequence() -> None:
    t = ParameterVector("t", 2)
    qc = QuantumCircuit(3)
    assert pool_block(qc, t, 2, 0) is qc
    ops = _ops(qc)
    assert [(n, q) for n, q, _ in ops] == [
        ("rz", (0,)),
        ("cx", (0, 2)),
        ("ry", (0,)),
        ("cx", (2, 0)),
        ("ry", (0,)),
    ]
    assert np.isclose(float(ops[0][2]), -pi / 2)
    assert [ops[k][2] for k in (2, 4)] == list(t)


def test_pool_block_parameters_act_on_sink() -> None:
    """Both pooling parameters change <Z_sink> for generic inputs (none is redundant)."""
    rng = np.random.default_rng(11)
    obs = SparsePauliOp("ZI")  # Z on the sink (qubit 1)
    for _ in range(5):
        prep = QuantumCircuit(2)
        prep.ry(rng.uniform(0.3, 2.8), 0)
        prep.ry(rng.uniform(0.3, 2.8), 1)
        prep.cx(0, 1)
        prep.rz(rng.uniform(-pi, pi), 1)
        prep.ry(rng.uniform(0.3, 2.8), 1)
        base = rng.uniform(-pi, pi, 2)

        def value(angles: np.ndarray, prep: QuantumCircuit = prep) -> float:
            qc = prep.copy()
            pool_block(qc, list(angles), 0, 1)
            return float(Statevector(qc).expectation_value(obs).real)

        for k in range(2):
            shifted = base.copy()
            shifted[k] += 0.8
            assert abs(value(shifted) - value(base)) > 1e-6


def test_conv_block_zero_weights_is_swap() -> None:
    qc = conv_block(QuantumCircuit(2), [0.0, 0.0, 0.0], 0, 1)
    assert Operator(qc).equiv(Operator(SwapGate()))
    # exact equality, not only up to a global phase
    assert np.allclose(Operator(qc).data, Operator(SwapGate()).data)


def test_conv_block_generic_is_entangling_not_identity() -> None:
    rng = np.random.default_rng(1)
    qc = conv_block(QuantumCircuit(2), list(rng.uniform(-pi, pi, 3)), 0, 1)
    op = Operator(qc)
    assert not op.equiv(Operator(np.eye(4)))
    assert not op.equiv(Operator(SwapGate()))
    state = Statevector.from_label("00").evolve(qc)
    reduced = partial_trace(state, [1])
    assert reduced.purity().real < 1 - 1e-3  # entangled


@needs_pauli_evolve_u
def test_pool_block_zero_weights_maps_sink_z_to_source_z() -> None:
    qc = pool_block(QuantumCircuit(2), [0.0, 0.0], 0, 1)
    # Heisenberg picture: U^dagger Z_sink U = Z_source
    evolved = Pauli("ZI").evolve(qc)  # Z on qubit 1 (sink)
    assert evolved.equiv(Pauli("IZ"))


@pytest.mark.parametrize(("block", "k"), [(conv_block, 3), (pool_block, 2)])
def test_block_errors(block: Any, k: int) -> None:
    qc = QuantumCircuit(2)
    t = ParameterVector("t", k)
    with pytest.raises(TypeError, match="QuantumCircuit"):
        block("not a circuit", t, 0, 1)
    with pytest.raises(ValueError, match=f"exactly {k} angles, got {k - 1}"):
        block(qc, t[:-1], 0, 1)
    with pytest.raises(ValueError, match=f"exactly {k} angles, got {k + 1}"):
        block(qc, [*t, 0.0], 0, 1)
    with pytest.raises(TypeError, match=f"sequence of {k} angles"):
        block(qc, "abc", 0, 1)
    with pytest.raises(TypeError, match=f"sequence of {k} angles"):
        block(qc, 1.0, 0, 1)
    with pytest.raises(TypeError, match="Parameter or a real number"):
        block(qc, [*t[:-1], "x"], 0, 1)
    with pytest.raises(TypeError, match="Parameter or a real number"):
        block(qc, [*t[:-1], True], 0, 1)
    with pytest.raises(ValueError, match="out of range"):
        block(qc, t, 0, 2)
    with pytest.raises(ValueError, match="at least 0"):
        block(qc, t, -1, 1)
    with pytest.raises(ValueError, match="different qubits"):
        block(qc, t, 1, 1)
    with pytest.raises(TypeError, match="integer"):
        block(qc, t, 0.0, 1)
    assert len(qc.data) == 0  # nothing appended on error


# ------------------------------------------------------------------------------------------
# qcnn_ansatz structure
# ------------------------------------------------------------------------------------------

ALL_SIZES = list(range(2, 17))


@pytest.mark.parametrize("n", ALL_SIZES)
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("reps", [1, 2])
def test_qcnn_structure_all_sizes(n: int, shared: bool, reps: int) -> None:
    qc = qcnn_ansatz(n, conv_reps=reps, share_weights=shared)
    # gate set: rz/ry with bare Parameters or fixed +-pi/2 rz, and cx only
    for name, qubits, param in _ops(qc):
        assert name in {"rz", "ry", "cx"}
        if name == "cx":
            assert len(qubits) == 2
        elif isinstance(param, Parameter):
            assert type(param).__name__ in {"Parameter", "ParameterVectorElement"}
        else:
            assert name == "rz"
            assert np.isclose(abs(float(param)), pi / 2)
    blocks = _parse_blocks(qc)  # also checks that pooled qubits are never touched again
    pools = [b for b in blocks if b["kind"] == "pool"]
    convs = [b for b in blocks if b["kind"] == "conv"]
    assert len(pools) == n - 1  # each pool removes exactly one qubit
    assert qc.metadata["readout_qubits"] == [n - 1]
    assert qc.metadata["depth"] == ceil(log2(n))
    assert qc.metadata["conv_reps"] == reps
    assert qc.metadata["share_weights"] is shared
    sources = {b["source"] for b in pools}
    assert sources == set(range(n - 1))
    assert qc.num_parameters == _expected_count(n, None, reps, shared)
    # parameter order: w[0..P-1], first used in increasing order
    names = [p.name for p in qc.parameters]
    assert names == [f"w[{i}]" for i in range(qc.num_parameters)]
    first_use: list[int] = []
    for b in blocks:
        for p in b["params"]:
            idx = p.index
            if idx not in first_use:
                first_use.append(idx)
    assert first_use == list(range(qc.num_parameters))
    if not shared:
        all_params = [p for b in blocks for p in b["params"]]
        assert len(set(all_params)) == len(all_params) == qc.num_parameters
    else:
        assert len(convs) >= 1


def test_qcnn_pairings_small_cases() -> None:
    def layout(n: int) -> list[tuple[str, int, int]]:
        out = []
        for b in _parse_blocks(qcnn_ansatz(n)):
            if b["kind"] == "conv":
                out.append(("c", b["a"], b["b"]))
            else:
                out.append(("p", b["source"], b["sink"]))
        return out

    # two active qubits: one conv block, no duplicate wrap pair
    assert layout(2) == [("c", 0, 1), ("p", 0, 1)]
    assert layout(3) == [
        ("c", 0, 1), ("c", 1, 2), ("c", 2, 0), ("p", 0, 1),
        ("c", 1, 2), ("p", 1, 2),
    ]  # fmt: skip
    assert layout(4) == [
        ("c", 0, 1), ("c", 2, 3), ("c", 1, 2), ("c", 3, 0), ("p", 0, 1), ("p", 2, 3),
        ("c", 1, 3), ("p", 1, 3),
    ]  # fmt: skip
    assert layout(5) == [
        ("c", 0, 1), ("c", 2, 3), ("c", 1, 2), ("c", 3, 4), ("c", 4, 0),
        ("p", 0, 1), ("p", 2, 3),
        ("c", 1, 3), ("c", 3, 4), ("c", 4, 1), ("p", 1, 3),
        ("c", 3, 4), ("p", 3, 4),
    ]  # fmt: skip


def test_qcnn_shared_weights_per_layer() -> None:
    qc = qcnn_ansatz(4, conv_reps=2)
    blocks = _parse_blocks(qc)
    layer_params = []
    for b in blocks:
        names = tuple(p.name for p in b["params"])
        if not layer_params or layer_params[-1][0] != (b["kind"], names):
            layer_params.append(((b["kind"], names), 1))
    # level 1: conv, conv, pool; level 2: conv, conv, pool -> 6 layers (3, 3, 2 params)
    assert [k for (k, _), _ in layer_params] == ["conv", "conv", "pool"] * 2
    sizes = [3, 3, 2, 3, 3, 2]
    starts = np.cumsum([0, *sizes[:-1]])
    assert [names for (_, names), _ in layer_params] == [
        tuple(f"w[{s0 + j}]" for j in range(size)) for s0, size in zip(starts, sizes, strict=True)
    ]


@pytest.mark.parametrize(("n", "depth", "readout"), [(4, 1, [1, 3]), (5, 1, [1, 3, 4]),
                                                     (5, 2, [3, 4]), (8, 2, [3, 7]),
                                                     (7, 3, [6])])  # fmt: skip
@pytest.mark.parametrize("shared", [True, False])
def test_qcnn_explicit_depth(n: int, depth: int, readout: list[int], shared: bool) -> None:
    qc = qcnn_ansatz(n, depth=depth, share_weights=shared)
    assert qc.metadata["readout_qubits"] == readout
    assert qc.metadata["depth"] == depth
    assert qc.num_parameters == _expected_count(n, depth, 1, shared)
    blocks = _parse_blocks(qc)
    surviving = set(range(n)) - {b["source"] for b in blocks if b["kind"] == "pool"}
    assert sorted(surviving) == readout


def test_qcnn_parameter_count_examples() -> None:
    assert qcnn_ansatz(2).num_parameters == 5
    assert qcnn_ansatz(4).num_parameters == 10
    assert qcnn_ansatz(5).num_parameters == 15
    # 5 qubits unshared: conv blocks 5 + 3 + 1, pool blocks 2 + 1 + 1
    assert qcnn_ansatz(5, share_weights=False).num_parameters == 3 * 9 + 2 * 4
    assert qcnn_ansatz(8, conv_reps=3).num_parameters == 3 * (3 * 3 + 2)
    # 4 qubits unshared, 2 reps: level 1 has 2 x 4 conv + 2 pool, level 2 has 2 x 1 conv + 1 pool
    assert qcnn_ansatz(4, share_weights=False, conv_reps=2).num_parameters == 3 * 10 + 2 * 3


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"n_qubits": 1}, ValueError, "n_qubits must be at least 2"),
        ({"n_qubits": "4"}, TypeError, "n_qubits must be an integer"),
        ({"n_qubits": 4, "depth": 3}, ValueError, r"depth=3 is larger than the maximum of 2"),
        ({"n_qubits": 4, "depth": 0}, ValueError, "depth must be at least 1"),
        ({"n_qubits": 4, "depth": 1.5}, TypeError, "depth must be an integer"),
        ({"n_qubits": 4, "conv_reps": 0}, ValueError, "conv_reps must be at least 1"),
        ({"n_qubits": 4, "share_weights": 1}, TypeError, "share_weights must be a bool"),
        ({"n_qubits": 4, "parameter_prefix": None}, TypeError, "parameter_prefix"),
    ],
)
def test_qcnn_errors(kwargs: dict[str, Any], error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        qcnn_ansatz(**kwargs)


def test_qcnn_depth_error_suggests_none() -> None:
    with pytest.raises(ValueError, match="depth=None"):
        qcnn_ansatz(2, depth=2)


# ------------------------------------------------------------------------------------------
# readout_observable
# ------------------------------------------------------------------------------------------


def test_readout_observable_mean_z() -> None:
    obs = readout_observable(4, [1, 3])
    expected = SparsePauliOp(["IIZI", "ZIII"], coeffs=[0.5, 0.5])
    assert obs.equiv(expected)
    assert obs.num_qubits == 4
    single = readout_observable(3, (np.int64(0),))
    assert single.equiv(SparsePauliOp("IIZ"))


@pytest.mark.parametrize(
    ("args", "error", "match"),
    [
        ((3, []), ValueError, "at least one"),
        ((3, [3]), ValueError, "out of range"),
        ((3, [1, 1]), ValueError, "distinct"),
        ((3, [-1]), ValueError, "at least 0"),
        ((3, "0"), TypeError, "sequence of ints"),
        ((3, 0), TypeError, "sequence of ints"),
        ((3, [0.0]), TypeError, "integer"),
        ((0, [0]), ValueError, "n_qubits"),
    ],
)
def test_readout_observable_errors(args: tuple[Any, Any], error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        readout_observable(*args)


# ------------------------------------------------------------------------------------------
# build_qcnn
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("n", "d"), [(2, 1), (2, 2), (3, 3), (4, 2), (5, 5), (6, 12), (16, 3)])
@pytest.mark.parametrize("shared", [True, False])
def test_build_qcnn_parameters(n: int, d: int, shared: bool) -> None:
    axes = ("ry", "rz") if d > n else ("ry",)
    qc, x, w, obs = build_qcnn(n, d, axes=axes, share_weights=shared)
    assert isinstance(x, ParameterVector)
    assert [p.name for p in x] == [f"x[{j}]" for j in range(d)]
    assert [p.name for p in w] == [f"w[{i}]" for i in range(len(w))]
    assert len(w) == _expected_count(n, None, 1, shared)
    assert set(qc.parameters) == set(x) | set(w)
    assert qc.num_parameters == d + len(w)
    assert qc.metadata["readout_qubits"] == [n - 1]
    assert obs.equiv(readout_observable(n, [n - 1]))
    assert qc.name == "qcnn"


def test_build_qcnn_options_and_defaults() -> None:
    qc, x, w, obs = build_qcnn(
        4, depth=1, conv_reps=2, feature_prefix="feat", weight_prefix="theta"
    )
    assert len(x) == 4
    assert x.name == "feat"
    assert w[0].name == "theta[0]"
    assert qc.metadata["readout_qubits"] == [1, 3]
    assert obs.equiv(SparsePauliOp(["IIZI", "ZIII"], coeffs=[0.5, 0.5]))


def test_build_qcnn_errors() -> None:
    with pytest.raises(ValueError, match="must differ"):
        build_qcnn(3, 3, feature_prefix="p", weight_prefix="p")
    with pytest.raises(ValueError, match="n_qubits must be at least 2"):
        build_qcnn(1, 1)
    with pytest.raises(ValueError, match="too many"):
        build_qcnn(3, 4)
    with pytest.raises(TypeError, match="weight_prefix"):
        build_qcnn(3, 3, weight_prefix=3)
    with pytest.raises(TypeError, match="unexpected keyword"):
        build_qcnn(3, 3, bogus=1)  # type: ignore[call-arg]


# ------------------------------------------------------------------------------------------
# functional checks with Statevector
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("shared", [True, False])
def test_readout_depends_on_every_feature(n: int, shared: bool) -> None:
    rng = np.random.default_rng(100 + n)
    for d in range(1, n + 1):
        qc, x, w, obs = build_qcnn(n, d, share_weights=shared)
        params = [*x, *w]
        xv = rng.uniform(0.2, pi - 0.2, d)
        wv = rng.uniform(-pi, pi, len(w))
        base = _expectation(qc, params, np.concatenate([xv, wv]), obs)
        assert -1 - 1e-12 <= base <= 1 + 1e-12
        for j in range(d):
            shifted = xv.copy()
            shifted[j] += 0.7
            value = _expectation(qc, params, np.concatenate([shifted, wv]), obs)
            assert abs(value - base) > 1e-6, f"feature {j} has no effect (n={n}, d={d})"


def _redundant_weight_indices(qc: QuantumCircuit) -> set[int]:
    redundant = set()
    for b in _parse_blocks(qc):
        if b["kind"] == "conv" and b["n_active"] == 2:
            redundant.add(b["params"][0].index)
    return redundant


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("reps", [1, 2])
def test_readout_depends_on_weights(n: int, shared: bool, reps: int) -> None:
    """Every weight matters except the documented redundant ones, which have zero effect."""
    rng = np.random.default_rng(7 * n + reps)
    qc, x, w, obs = build_qcnn(n, n, share_weights=shared, conv_reps=reps)
    params = [*x, *w]
    redundant = _redundant_weight_indices(qcnn_ansatz(n, share_weights=shared, conv_reps=reps))
    assert redundant  # documented: conv t0 in the final two-qubit level
    xv = rng.uniform(0.2, pi - 0.2, n)
    wv = rng.uniform(-pi, pi, len(w))
    base = _expectation(qc, params, np.concatenate([xv, wv]), obs)
    for i in range(len(w)):
        shifted = wv.copy()
        shifted[i] += 0.9
        delta = abs(_expectation(qc, params, np.concatenate([xv, shifted]), obs) - base)
        if i in redundant:
            assert delta < 1e-10, f"weight {i} documented as redundant but changes the readout"
        else:
            assert delta > 1e-6, f"weight {i} has no effect (n={n})"


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize("shared", [True, False])
def test_every_pooling_parameter_affects_readout(n: int, shared: bool) -> None:
    rng = np.random.default_rng(1000 + n)
    qc, x, w, obs = build_qcnn(n, n, share_weights=shared)
    pool_params = {
        p.index for b in _parse_blocks(qcnn_ansatz(n, share_weights=shared))
        if b["kind"] == "pool" for p in b["params"]
    }  # fmt: skip
    assert len(pool_params) == (2 * ceil(log2(n)) if shared else 2 * (n - 1))
    params = [*x, *w]
    xv = rng.uniform(0.2, pi - 0.2, n)
    wv = rng.uniform(-pi, pi, len(w))
    base = _expectation(qc, params, np.concatenate([xv, wv]), obs)
    for i in sorted(pool_params):
        shifted = wv.copy()
        shifted[i] += 0.8
        delta = abs(_expectation(qc, params, np.concatenate([xv, shifted]), obs) - base)
        assert delta > 1e-6, f"pooling weight {i} has no effect (n={n}, shared={shared})"


@pytest.mark.parametrize(("n", "depth"), [(2, None), (3, None), (4, None), (5, None), (6, 1),
                                          (7, 2), (8, None)])  # fmt: skip
@needs_pauli_evolve_u
def test_zero_weights_give_mean_cosine(n: int, depth: int | None) -> None:
    """With zero weights the readout is the mean of cos(angle) on k input qubits."""
    rng = np.random.default_rng(n)
    qc, x, w, obs = build_qcnn(n, n, depth=depth)
    xv = rng.uniform(0, pi, n)
    value = _expectation(qc, [*x, *w], np.concatenate([xv, np.zeros(len(w))]), obs)
    ansatz = qcnn_ansatz(n, depth=depth)
    zero = ansatz.assign_parameters(np.zeros(ansatz.num_parameters))
    sources = []
    for q in ansatz.metadata["readout_qubits"]:
        label = ["I"] * n
        label[n - 1 - q] = "Z"
        evolved = Pauli("".join(label)).evolve(zero)  # Heisenberg picture
        assert evolved.phase == 0
        assert sum(evolved.z) == 1
        assert not evolved.x.any()
        sources.append(int(np.flatnonzero(evolved.z)[0]))
    assert len(set(sources)) == len(sources)
    assert np.isclose(value, np.mean(np.cos(xv[sources])))
    if n == 2:
        assert np.isclose(value, np.cos(xv[1]))


# ------------------------------------------------------------------------------------------
# registries and docstrings
# ------------------------------------------------------------------------------------------


def test_registries() -> None:
    assert get_feature_map("angle") is angle_feature_map
    assert get_feature_map(" Angle ") is angle_feature_map
    assert get_ansatz("qcnn") is qcnn_ansatz

    def custom(n_qubits: int) -> QuantumCircuit:
        return QuantumCircuit(n_qubits)

    assert get_ansatz(custom) is custom
    assert get_feature_map(custom) is custom
    with pytest.raises(ValueError, match=r"Unknown feature map 'rbf'.*'angle'"):
        get_feature_map("rbf")
    with pytest.raises(ValueError, match=r"Unknown ansatz 'mera'.*'qcnn'"):
        get_ansatz("mera")
    with pytest.raises(TypeError, match="name or a callable"):
        get_ansatz(3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="name or a callable"):
        get_feature_map(None)  # type: ignore[arg-type]


def test_docstring_examples() -> None:
    result = doctest.testmod(circuits, raise_on_error=False)
    assert result.attempted > 0
    assert result.failed == 0


# ------------------------------------------------------------------------------------------
# hardware-efficient ansatz
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entanglement", "n", "pairs"),
    [
        ("linear", 4, [(0, 1), (1, 2), (2, 3)]),
        ("ring", 4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
        ("ring", 2, [(0, 1)]),
        ("full", 4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
        ("linear", 1, []),
    ],
)
def test_hardware_efficient_structure(
    entanglement: str, n: int, pairs: list[tuple[int, int]]
) -> None:
    qc = hardware_efficient_ansatz(n, depth=2, entanglement=entanglement)
    ops = _ops(qc)
    expected: list[tuple[str, tuple[int, ...]]] = []
    for layer in range(3):
        for q in range(n):
            expected.extend((axis, (q,)) for axis in ("ry", "rz"))
        if layer < 2:
            expected.extend(("cz", pair) for pair in pairs)
    assert [(name, qubits) for name, qubits, _ in ops] == expected
    k = 3 * n * 2
    assert qc.num_parameters == k
    # Weights are bare parameters in circuit order, which is the sorted parameter order.
    names = [p.name for name, _, p in ops if name != "cz"]
    assert names == [f"w[{i}]" for i in range(k)]
    assert [p.name for p in qc.parameters] == names
    meta = qc.metadata
    assert meta["readout_qubits"] == list(range(n))
    assert meta["depth"] == 2
    assert meta["entanglement"] == entanglement
    assert len(meta["segments"]) == 2
    assert meta["segments"][0] == 0
    assert ops[meta["segments"][1]][0] == "ry"
    assert ops[meta["segments"][1] - 1][0] == ("cz" if pairs else "rz")


def test_hardware_efficient_options_and_errors() -> None:
    qc = hardware_efficient_ansatz(3, depth=1, rotations="rx", parameter_prefix="t")
    assert [name for name, _, _ in _ops(qc)] == ["rx"] * 3 + ["cz"] * 2 + ["rx"] * 3
    assert qc.parameters[0].name == "t[0]"
    assert hardware_efficient_ansatz(3).metadata["depth"] == 2
    with pytest.raises(ValueError, match="at least 1"):
        hardware_efficient_ansatz(0)
    with pytest.raises(ValueError, match="at least 1"):
        hardware_efficient_ansatz(2, depth=0)
    with pytest.raises(ValueError, match="Unknown entanglement 'star'"):
        hardware_efficient_ansatz(2, entanglement="star")
    with pytest.raises(TypeError, match="entanglement must be a string"):
        hardware_efficient_ansatz(2, entanglement=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown rotation axis"):
        hardware_efficient_ansatz(2, rotations=("ry", "rq"))
    with pytest.raises(TypeError, match="integer"):
        hardware_efficient_ansatz(2, depth=1.5)  # type: ignore[arg-type]


def _check_values_and_gradients(qc: QuantumCircuit, x: list[Any], w: list[Any]) -> None:
    from qascade.execution import StatevectorEngine

    obs = readout_observable(qc.num_qubits, qc.metadata["readout_qubits"])
    compiled = StatevectorEngine().compile(qc, obs, (*x, *w))
    assert compiled.supports_gradient
    rng = np.random.default_rng(3)
    values = rng.uniform(-pi, pi, size=(4, len(x) + len(w)))
    reference = [_expectation(qc, [*x, *w], row, obs) for row in values]
    np.testing.assert_allclose(compiled.expectation(values), reference, atol=1e-12)
    wrt = list(range(len(x), len(x) + len(w)))
    _, grad = compiled.value_and_gradient(values, wrt)
    eps = 1e-6
    for r, row in enumerate(values):
        numeric = []
        for c in wrt:
            up, down = row.copy(), row.copy()
            up[c] += eps
            down[c] -= eps
            numeric.append(
                (_expectation(qc, [*x, *w], up, obs) - _expectation(qc, [*x, *w], down, obs))
                / (2 * eps)
            )
        np.testing.assert_allclose(grad[r], numeric, atol=1e-6)


@pytest.mark.parametrize("entanglement", ["linear", "ring", "full"])
def test_hardware_efficient_matches_statevector_and_gradient(entanglement: str) -> None:
    n = 3
    feature_map = angle_feature_map(n, n)
    ansatz = hardware_efficient_ansatz(
        n, depth=2, rotations=("rx", "ry", "rz"), entanglement=entanglement
    )
    qc = feature_map.compose(ansatz)
    qc.metadata = ansatz.metadata
    _check_values_and_gradients(qc, list(feature_map.parameters), list(ansatz.parameters))


def test_reuploaded_circuit_matches_statevector_and_gradient() -> None:
    feature_map = angle_feature_map(3, 3)
    ansatz = hardware_efficient_ansatz(3, depth=3)
    qc = circuits._compose_with_reuploading(feature_map, ansatz, 3)
    _check_values_and_gradients(qc, list(feature_map.parameters), list(ansatz.parameters))


def test_hardware_efficient_zero_weights_leave_ground_state() -> None:
    qc = hardware_efficient_ansatz(3)
    bound = qc.assign_parameters(dict.fromkeys(qc.parameters, 0.0))
    obs = readout_observable(3, qc.metadata["readout_qubits"])
    assert Statevector(bound).expectation_value(obs).real == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------
# public registry and re-uploading composition
# ------------------------------------------------------------------------------------------


@pytest.fixture
def clean_registry() -> Any:
    maps, ansatze = dict(circuits._FEATURE_MAPS), dict(circuits._ANSATZE)
    yield
    circuits._FEATURE_MAPS.clear()
    circuits._FEATURE_MAPS.update(maps)
    circuits._ANSATZE.clear()
    circuits._ANSATZE.update(ansatze)


def _one_layer(n_qubits: int) -> QuantumCircuit:
    qc = QuantumCircuit(n_qubits)
    for q, p in enumerate(ParameterVector("v", n_qubits)):
        qc.ry(p, q)
    return qc


def test_register_ansatz(clean_registry: Any) -> None:
    register_ansatz("Test_Registered ", _one_layer)
    assert get_ansatz("test_registered") is _one_layer
    assert get_ansatz("TEST_REGISTERED") is _one_layer
    with pytest.raises(ValueError, match="is already registered"):
        register_ansatz("test_registered", qcnn_ansatz)
    assert get_ansatz("test_registered") is _one_layer
    register_ansatz("test_registered", qcnn_ansatz, overwrite=True)
    assert get_ansatz("test_registered") is qcnn_ansatz
    for builtin in ("qcnn", "hardware_efficient", "QCNN"):
        with pytest.raises(ValueError, match="built-in ansatz"):
            register_ansatz(builtin, _one_layer, overwrite=True)
    assert get_ansatz("qcnn") is qcnn_ansatz
    with pytest.raises(TypeError, match="non-empty string"):
        register_ansatz("  ", _one_layer)
    with pytest.raises(TypeError, match="non-empty string"):
        register_ansatz(3, _one_layer)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="callable"):
        register_ansatz("nope", "qcnn")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="overwrite must be a bool"):
        register_ansatz("nope", _one_layer, overwrite=1)  # type: ignore[arg-type]
    assert "nope" not in circuits._ANSATZE


def test_register_feature_map(clean_registry: Any) -> None:
    register_feature_map("mine", angle_feature_map)
    assert get_feature_map("Mine") is angle_feature_map
    with pytest.raises(ValueError, match="is already registered"):
        register_feature_map("mine", angle_feature_map)
    register_feature_map("mine", _one_layer, overwrite=True)
    assert get_feature_map("mine") is _one_layer
    with pytest.raises(ValueError, match="built-in feature map"):
        register_feature_map("angle", _one_layer, overwrite=True)
    # The two registries are separate namespaces.
    assert "mine" not in circuits._ANSATZE


def test_compose_with_reuploading_places_the_map() -> None:
    fm = angle_feature_map(2, 2)
    ansatz = hardware_efficient_ansatz(2, depth=3)
    plain = circuits._compose_with_reuploading(fm, ansatz, 1)
    assert plain == fm.compose(ansatz)
    twice = circuits._compose_with_reuploading(fm, ansatz, 2)
    block = ["ry", "rz"] * 2 + ["cz"]
    expected = ["ry"] * 2 + block + ["ry"] * 2 + block + block + ["ry", "rz"] * 2
    assert [name for name, _, _ in _ops(twice)] == expected
    assert [p.name for p in twice.parameters] == [p.name for p in plain.parameters]
    assert twice.metadata["reuploading"] == 2
    assert "segments" not in twice.metadata
    with pytest.raises(ValueError, match="larger than the 3 blocks"):
        circuits._compose_with_reuploading(fm, ansatz, 4)
    with pytest.raises(ValueError, match="'qcnn' ansatz does not support"):
        circuits._compose_with_reuploading(fm, qcnn_ansatz(2), 2)


# ------------------------------------------------------------------------------------------
# ZZ and IQP feature maps (derived parameters)
# ------------------------------------------------------------------------------------------


def _bound(qc: QuantumCircuit, features: np.ndarray) -> QuantumCircuit:
    values = qc.metadata["feature_transform"](features[None, :])[0]
    return qc.assign_parameters(dict(zip(qc.parameters, values, strict=True)))


def test_zz_feature_map_structure() -> None:
    qc = zz_feature_map(3, reps=2, entanglement="linear")
    assert qc.num_parameters == 3 + 2
    assert qc.count_ops() == {"h": 6, "p": 6 + 4, "cx": 8}
    assert [p.name for p in qc.parameters] == [f"x[{i}]" for i in range(5)]
    assert qc.metadata["feature_transform"].pairs == ((0, 1), (1, 2))
    assert zz_feature_map(4, 2, entanglement="full").num_parameters == 3
    assert zz_feature_map(4, entanglement="full").num_parameters == 4 + 6
    assert zz_feature_map(3, entanglement="ring").metadata["feature_transform"].pairs == (
        (0, 1),
        (1, 2),
        (2, 0),
    )
    one = zz_feature_map(1)
    assert one.num_parameters == 1
    assert "cx" not in one.count_ops()
    # Fewer features than qubits: the other qubits stay idle.
    assert zz_feature_map(4, 2, reps=1).count_ops() == {"h": 2, "p": 3, "cx": 2}


@pytest.mark.parametrize("entanglement", ["linear", "ring", "full"])
@pytest.mark.parametrize("reps", [1, 2])
def test_zz_feature_map_matches_qiskit(entanglement: str, reps: int) -> None:
    from qiskit.circuit.library import zz_feature_map as qiskit_zz

    x = np.array([0.3, 1.1, 2.0, -0.7])
    qiskit_entanglement = "circular" if entanglement == "ring" else entanglement
    ours = _bound(zz_feature_map(4, reps=reps, entanglement=entanglement), x)
    theirs = qiskit_zz(4, reps=reps, entanglement=qiskit_entanglement)
    theirs = theirs.assign_parameters(dict(zip(theirs.parameters, x, strict=True)))
    np.testing.assert_allclose(Statevector(ours).data, Statevector(theirs).data, atol=1e-12)


@pytest.mark.parametrize("entanglement", ["linear", "full"])
def test_iqp_feature_map_matches_diagonal_formula(entanglement: str) -> None:
    n = 3
    x = np.array([0.4, 1.3, 2.2])
    qc = iqp_feature_map(n, reps=1, entanglement=entanglement)
    pairs = qc.metadata["feature_transform"].pairs
    assert qc.count_ops() == {"h": 3, "p": 3 + len(pairs), "cx": 2 * len(pairs)}
    state = Statevector(_bound(qc, x)).data
    expected = np.zeros(2**n, dtype=complex)
    for index in range(2**n):
        bits = [(index >> q) & 1 for q in range(n)]  # little endian: qubit q is bit q
        phase = sum(x[q] * bits[q] for q in range(n))
        phase += sum(x[i] * x[j] * (bits[i] ^ bits[j]) for i, j in pairs)
        expected[index] = np.exp(1j * phase) / np.sqrt(2**n)
    np.testing.assert_allclose(state, expected, atol=1e-12)


def test_pairwise_products_values_and_pickle() -> None:
    import pickle

    angles = np.array([[0.5, 1.0, 2.0], [0.0, 3.0, 1.0]])
    zz = zz_feature_map(3, entanglement="linear").metadata["feature_transform"]
    out = zz(angles)
    assert out.shape == (2, 5)
    np.testing.assert_array_equal(out[:, :3], angles)
    np.testing.assert_allclose(out[:, 3], (pi - angles[:, 0]) * (pi - angles[:, 1]))
    np.testing.assert_allclose(out[:, 4], (pi - angles[:, 1]) * (pi - angles[:, 2]))
    iqp = iqp_feature_map(3, entanglement="linear").metadata["feature_transform"]
    np.testing.assert_allclose(iqp(angles)[:, 3:], angles[:, [0, 1]] * angles[:, [1, 2]])
    assert pickle.loads(pickle.dumps(zz)) == zz


@pytest.mark.parametrize("make", [zz_feature_map, iqp_feature_map])
def test_pairwise_maps_match_statevector_and_gradient(make: Any) -> None:
    feature_map = make(3, entanglement="full")
    ansatz = hardware_efficient_ansatz(3, depth=2)
    qc = circuits._compose_with_reuploading(feature_map, ansatz, 1)
    _check_values_and_gradients(qc, list(feature_map.parameters), list(ansatz.parameters))
    qc = circuits._compose_with_reuploading(feature_map, ansatz, 2)
    _check_values_and_gradients(qc, list(feature_map.parameters), list(ansatz.parameters))


def test_pairwise_maps_are_registered() -> None:
    assert get_feature_map("zz") is zz_feature_map
    assert get_feature_map(" IQP ") is iqp_feature_map
    for name in ("zz", "iqp"):
        with pytest.raises(ValueError, match="built-in feature map"):
            register_feature_map(name, angle_feature_map, overwrite=True)


@pytest.mark.parametrize("make", [zz_feature_map, iqp_feature_map])
@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"n_qubits": 0}, ValueError, "n_qubits must be at least 1"),
        ({"n_qubits": 2, "n_features": 3}, ValueError, "one feature per qubit"),
        ({"n_qubits": 2, "reps": 0}, ValueError, "reps must be at least 1"),
        ({"n_qubits": 2, "entanglement": "star"}, ValueError, "Unknown entanglement"),
        ({"n_qubits": 2, "entanglement": 1}, TypeError, "entanglement must be a string"),
        ({"n_qubits": 2, "reps": 1.5}, TypeError, "reps must be an integer"),
        ({"n_qubits": 2, "parameter_prefix": ""}, ValueError, "non-empty"),
    ],
)
def test_pairwise_map_errors(make: Any, kwargs: dict[str, Any], error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        make(**kwargs)
