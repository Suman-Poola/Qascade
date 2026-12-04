"""Tests for StatevectorEngine against qiskit.quantum_info.Statevector and finite differences."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from qiskit.circuit import Parameter, ParameterVector, QuantumCircuit
from qiskit.circuit.library import Initialize, UnitaryGate
from qiskit.quantum_info import SparsePauliOp, Statevector, random_unitary

from qascade.circuits import build_qcnn
from qascade.exceptions import NotSupportedError
from qascade.execution import ResourceUsage, StatevectorEngine, _statevector
from qascade.execution._analysis import analyze_circuit

ONE_QUBIT_ROTATIONS = ("rx", "ry", "rz", "p")
TWO_QUBIT_ROTATIONS = ("rxx", "ryy", "rzz", "rzx")
ONE_QUBIT_FIXED = ("h", "x", "s", "sdg", "t")
TWO_QUBIT_FIXED = ("cx", "cz", "swap")


def random_circuit(num_qubits, num_gates, rng, num_parameters=4, fixed_fraction=0.4):
    """Random circuit over the supported gate set with shared, affine parameters."""
    params = ParameterVector("w", num_parameters)
    qc = QuantumCircuit(num_qubits)
    for _ in range(num_gates):
        if rng.random() < fixed_fraction:
            choices = list(ONE_QUBIT_FIXED)
            if num_qubits >= 2:
                choices += TWO_QUBIT_FIXED
            if num_qubits >= 3:
                choices.append("ccx")
            name = choices[rng.integers(len(choices))]
            k = {"ccx": 3}.get(name, 2 if name in TWO_QUBIT_FIXED else 1)
            qubits = [int(q) for q in rng.choice(num_qubits, size=k, replace=False)]
            getattr(qc, name)(*qubits)
            continue
        names = list(ONE_QUBIT_ROTATIONS) + (list(TWO_QUBIT_ROTATIONS) if num_qubits >= 2 else [])
        name = names[rng.integers(len(names))]
        k = 2 if name in TWO_QUBIT_ROTATIONS else 1
        qubits = [int(q) for q in rng.choice(num_qubits, size=k, replace=False)]
        p = params[rng.integers(num_parameters)]
        form = rng.integers(4)
        if form == 0:
            angle = p
        elif form == 1:
            angle = -p
        elif form == 2:
            angle = float(rng.normal()) * p + float(rng.normal())
        else:
            angle = float(rng.uniform(-np.pi, np.pi))  # bound angle: a fixed gate
        getattr(qc, name)(angle, *qubits)
    return qc


def random_observable(num_qubits, rng, num_terms=4):
    labels = ["".join(rng.choice(list("IXYZ"), size=num_qubits)) for _ in range(num_terms)]
    labels.append("I" * num_qubits)
    coeffs = rng.normal(size=len(labels))
    return SparsePauliOp(labels, coeffs)


def reference_values(circuit, observable, parameters, values):
    out = []
    for row in values:
        bound = circuit.assign_parameters(dict(zip(parameters, row, strict=True)))
        out.append(Statevector(bound).expectation_value(observable).real)
    return np.array(out)


def finite_difference(compiled, values, wrt, step=1e-5):
    grads = np.zeros((values.shape[0], len(wrt)))
    for k, j in enumerate(wrt):
        e = np.zeros(values.shape[1])
        e[j] = step
        grads[:, k] = (compiled.expectation(values + e) - compiled.expectation(values - e)) / (
            2 * step
        )
    return grads


# --------------------------------------------------------------------------- values


@pytest.mark.parametrize("num_qubits", [1, 2, 3, 4, 5, 6])
def test_expectation_matches_qiskit_statevector(num_qubits):
    rng = np.random.default_rng(100 + num_qubits)
    engine = StatevectorEngine()
    for _ in range(8):
        qc = random_circuit(num_qubits, int(rng.integers(5, 30)), rng)
        obs = random_observable(num_qubits, rng)
        compiled = engine.compile(qc, obs)
        values = rng.uniform(-np.pi, np.pi, size=(3, compiled.num_parameters))
        expected = reference_values(qc, obs, compiled.parameters, values)
        np.testing.assert_allclose(compiled.expectation(values), expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("num_qubits", [7, 8])
def test_expectation_matches_qiskit_statevector_tensor_path(num_qubits):
    # Above 6 qubits fixed gates are applied one at a time by tensor contraction.
    rng = np.random.default_rng(7 * num_qubits)
    qc = random_circuit(num_qubits, 40, rng, num_parameters=5)
    qc.append(UnitaryGate(random_unitary(4, seed=3)), [5, 1])
    qc.ry(2 * qc.parameters[0] - 0.1, 6)
    obs = random_observable(num_qubits, rng, num_terms=6)
    compiled = StatevectorEngine().compile(qc, obs)
    values = rng.uniform(-np.pi, np.pi, size=(3, compiled.num_parameters))
    expected = reference_values(qc, obs, compiled.parameters, values)
    np.testing.assert_allclose(compiled.expectation(values), expected, rtol=0, atol=1e-10)
    value, grad = compiled.value_and_gradient(values, range(compiled.num_parameters))
    np.testing.assert_allclose(value, expected, rtol=0, atol=1e-10)
    fd = finite_difference(compiled, values, range(compiled.num_parameters))
    np.testing.assert_allclose(grad, fd, rtol=0, atol=1e-7)


def test_endianness_with_asymmetric_circuit_and_observable():
    p = Parameter("p")
    qc = QuantumCircuit(3)
    qc.x(0)  # qubit 0 is the least significant bit
    qc.ry(p, 1)
    qc.rzx(0.4, 1, 2)  # Z on qubit 1, X on qubit 2
    obs = SparsePauliOp(["IIZ", "IZI", "ZII", "XIZ"], [1.0, 2.0, 4.0, 0.5])
    compiled = StatevectorEngine().compile(qc, obs)
    values = np.array([[0.0], [0.3], [2.0]])
    expected = reference_values(qc, obs, compiled.parameters, values)
    np.testing.assert_allclose(compiled.expectation(values), expected, atol=1e-12)
    # Z on qubit 0 alone gives -1 for every sample: the flipped bit is the least significant.
    z0 = StatevectorEngine().compile(qc, SparsePauliOp("IIZ")).expectation(values)
    np.testing.assert_allclose(z0, -1.0, atol=1e-12)
    # rzx(0.4) rotates qubit 2 (X there) controlled on Z of qubit 1: <Z_2> = cos(0.4).
    z2 = StatevectorEngine().compile(qc, SparsePauliOp("ZII")).expectation(values)
    np.testing.assert_allclose(z2, np.cos(0.4), atol=1e-12)
    # <Z_1> = cos(p) for ry(p) on |0>, unaffected by the rzx (Z on qubit 1 commutes).
    z1 = StatevectorEngine().compile(qc, SparsePauliOp("IZI")).expectation(values)
    np.testing.assert_allclose(z1, np.cos(values[:, 0]), atol=1e-12)


def test_fixed_gate_variety_and_fusion_paths():
    rng = np.random.default_rng(5)
    w = ParameterVector("w", 3)
    qc = QuantumCircuit(3)
    qc.h([0, 1, 2])  # dense prefix, precomputed once
    qc.rx(w[0], 0)
    qc.s(1)
    qc.cz(0, 2)
    qc.t(2)  # diagonal monomial block
    qc.ry(w[1], 1)
    qc.cx(0, 1)
    qc.swap(1, 2)
    qc.ccx(0, 1, 2)  # permutation block
    qc.rzz(w[2], 0, 2)
    qc.append(UnitaryGate(random_unitary(8, seed=1)), [2, 0, 1])  # dense 3-qubit block
    qc.rxx(w[0], 1, 2)
    qc.barrier()
    qc.delay(100, 0)
    sub = QuantumCircuit(2)
    sub.h(0)
    sub.cx(0, 1)
    qc.append(sub.to_instruction(), [2, 0])  # composite instruction, via Operator
    qc.global_phase = 0.7
    obs = random_observable(3, rng)
    compiled = StatevectorEngine().compile(qc, obs)
    values = rng.uniform(-3, 3, size=(4, 3))
    expected = reference_values(qc, obs, compiled.parameters, values)
    np.testing.assert_allclose(compiled.expectation(values), expected, atol=1e-10)
    _, grad = compiled.value_and_gradient(values, [0, 1, 2])
    np.testing.assert_allclose(grad, finite_difference(compiled, values, [0, 1, 2]), atol=1e-7)


def test_circuit_without_rotations():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    obs = SparsePauliOp(["XX", "ZZ", "XI"], [1.0, 0.5, 2.0])
    compiled = StatevectorEngine().compile(qc, obs)
    assert compiled.num_parameters == 0
    np.testing.assert_allclose(compiled.expectation(np.zeros((3, 0))), [1.5] * 3, atol=1e-12)
    value, grad = compiled.value_and_gradient(np.zeros((2, 0)), [])
    np.testing.assert_allclose(value, [1.5, 1.5], atol=1e-12)
    assert grad.shape == (2, 0)
    assert compiled.usage == ResourceUsage(5, 2, 5)


def test_parametric_global_phase_is_ignored():
    p = Parameter("p")
    qc = QuantumCircuit(1)
    qc.ry(p, 0)
    qc.global_phase = 3 * p
    compiled = StatevectorEngine().compile(qc, SparsePauliOp("Z"))
    value, grad = compiled.value_and_gradient(np.array([[0.4]]), [0])
    np.testing.assert_allclose(value, np.cos(0.4), atol=1e-12)
    np.testing.assert_allclose(grad[:, 0], -np.sin(0.4), atol=1e-12)


# --------------------------------------------------------------------------- gradients


@pytest.mark.parametrize("num_qubits", [1, 2, 3, 4, 5])
def test_adjoint_gradient_matches_finite_differences(num_qubits):
    rng = np.random.default_rng(200 + num_qubits)
    engine = StatevectorEngine()
    for _ in range(4):
        qc = random_circuit(num_qubits, int(rng.integers(5, 25)), rng)
        obs = random_observable(num_qubits, rng)
        compiled = engine.compile(qc, obs)
        values = rng.uniform(-np.pi, np.pi, size=(3, compiled.num_parameters))
        wrt = list(range(compiled.num_parameters))
        value, grad = compiled.value_and_gradient(values, wrt)
        np.testing.assert_allclose(value, compiled.expectation(values), atol=1e-12)
        np.testing.assert_allclose(grad, finite_difference(compiled, values, wrt), atol=1e-7)


def test_shared_parameters_and_affine_expressions():
    p, q = Parameter("p"), Parameter("q")
    qc = QuantumCircuit(2)
    qc.rx(2 * p + 0.3, 0)
    qc.ry(-p, 1)
    qc.cx(0, 1)
    qc.rzz(p / 3 - 0.2, 0, 1)
    qc.ryy(q, 0, 1)
    qc.p(-1.5 * q + 1, 1)
    qc.rz(p, 0)
    qc.h(0)
    obs = SparsePauliOp(["ZX", "YI", "IZ"], [0.7, -0.4, 1.1])
    compiled = StatevectorEngine().compile(qc, obs)
    values = np.array([[0.1, -0.7], [1.3, 2.2], [-2.0, 0.4]])
    expected = reference_values(qc, obs, compiled.parameters, values)
    value, grad = compiled.value_and_gradient(values, [0, 1])
    # p occurs in 4 gates, q in 2: 3 samples * (1 + 2 * 6).
    np.testing.assert_array_equal(analyze_circuit(qc).shift_counts, [4, 2])
    assert compiled.usage.circuit_executions == 3 * (1 + 2 * 6)
    np.testing.assert_allclose(value, expected, atol=1e-12)
    np.testing.assert_allclose(grad, finite_difference(compiled, values, [0, 1]), atol=1e-7)


def test_parameter_order_explicit_and_wrt_subsets():
    a, b, c = Parameter("a"), Parameter("b"), Parameter("c")
    qc = QuantumCircuit(2)
    qc.ry(c, 0)  # insertion order c, a, b differs from sorted order a, b, c
    qc.rx(a, 1)
    qc.cx(0, 1)
    qc.rz(b, 1)
    qc.ry(a + 0.5, 0)
    obs = SparsePauliOp(["XY", "ZI", "IX"], [0.3, 0.9, -0.5])
    engine = StatevectorEngine()
    default = engine.compile(qc, obs)
    assert default.parameters == (a, b, c)
    order = [c, a, b]
    explicit = engine.compile(qc, obs, parameters=order)
    assert explicit.parameters == (c, a, b)
    rng = np.random.default_rng(0)
    x_default = rng.uniform(-3, 3, size=(5, 3))
    x_explicit = x_default[:, [2, 0, 1]]  # columns c, a, b
    np.testing.assert_allclose(
        explicit.expectation(x_explicit), default.expectation(x_default), atol=1e-12
    )
    np.testing.assert_allclose(
        default.expectation(x_default),
        reference_values(qc, obs, default.parameters, x_default),
        atol=1e-12,
    )
    _, full = default.value_and_gradient(x_default, [0, 1, 2])
    # wrt subsets, in any order, are the matching columns of the full gradient.
    for wrt in ([2], [1, 0], [2, 0]):
        _, sub = default.value_and_gradient(x_default, wrt)
        np.testing.assert_allclose(sub, full[:, wrt], atol=1e-12)
    _, sub = explicit.value_and_gradient(x_explicit, [1])  # column 1 is `a`
    np.testing.assert_allclose(sub[:, 0], full[:, 0], atol=1e-12)


def test_extra_parameter_has_zero_gradient():
    p, extra = Parameter("p"), Parameter("unused")
    qc = QuantumCircuit(1)
    qc.rx(p, 0)
    compiled = StatevectorEngine().compile(qc, SparsePauliOp("Z"), parameters=[extra, p])
    value, grad = compiled.value_and_gradient(np.array([[5.0, 0.3]]), [0, 1])
    np.testing.assert_allclose(value, [np.cos(0.3)], atol=1e-12)
    np.testing.assert_allclose(grad, [[0.0, -np.sin(0.3)]], atol=1e-12)
    assert compiled.usage.circuit_executions == 1 * (1 + 2 * 1)


def test_single_sample_and_integer_values():
    p = Parameter("p")
    qc = QuantumCircuit(1)
    qc.ry(p, 0)
    compiled = StatevectorEngine().compile(qc, SparsePauliOp("X"))
    value, grad = compiled.value_and_gradient([[1]], [0])
    assert value.shape == (1,)
    assert grad.shape == (1, 1)
    np.testing.assert_allclose(value, [np.sin(1.0)], atol=1e-12)
    np.testing.assert_allclose(grad, [[np.cos(1.0)]], atol=1e-12)
    assert value.dtype == np.float64


def test_gradient_with_rotation_after_non_wrt_gates():
    # Gates after and between wrt rotations must be un-applied correctly in the backward pass.
    w = ParameterVector("w", 3)
    qc = QuantumCircuit(2)
    qc.ry(w[0], 0)
    qc.h(1)
    qc.rx(w[1], 1)
    qc.cx(1, 0)
    qc.rzx(w[2], 0, 1)
    qc.s(0)
    obs = SparsePauliOp(["YZ", "XX"], [1.0, 0.25])
    compiled = StatevectorEngine().compile(qc, obs)
    x = np.array([[0.3, -1.2, 2.1], [1.0, 0.2, -0.4]])
    full_fd = finite_difference(compiled, x, [0, 1, 2])
    for wrt in ([0], [1], [2], [2, 0]):
        _, grad = compiled.value_and_gradient(x, wrt)
        np.testing.assert_allclose(grad, full_fd[:, wrt], atol=1e-7)


def test_usage_accounting():
    w = ParameterVector("w", 2)
    qc = QuantumCircuit(2)
    qc.rx(w[0], 0)
    qc.ry(w[0], 1)
    qc.rzz(w[1], 0, 1)
    compiled = StatevectorEngine().compile(qc, SparsePauliOp("ZZ"))
    compiled.expectation(np.zeros((7, 2)))
    assert compiled.usage == ResourceUsage(7, 0, 7)
    compiled.value_and_gradient(np.zeros((4, 2)), [0])  # G = 2
    assert compiled.usage == ResourceUsage(11, 4, 7 + 4 * 5)
    compiled.value_and_gradient(np.zeros((3, 2)), [0, 1])  # G = 3
    assert compiled.usage == ResourceUsage(14, 7, 27 + 3 * 7)
    compiled.value_and_gradient(np.zeros((2, 2)), [])  # G = 0
    assert compiled.usage == ResourceUsage(16, 9, 48 + 2)


def monomial_circuit(num_qubits, num_gates, rng):
    """Random circuit whose fixed gates are all permutation-and-phase gates."""
    params = ParameterVector("w", 4)
    qc = QuantumCircuit(num_qubits)
    for _ in range(num_gates):
        kind = rng.integers(6)
        a, b, c = (int(q) for q in rng.choice(num_qubits, size=3, replace=False))
        if kind == 0:
            qc.cx(a, b)
        elif kind == 1:
            qc.cz(a, b)
        elif kind == 2:
            qc.swap(a, b)
        elif kind == 3:
            getattr(qc, ("x", "s", "t", "sdg")[rng.integers(4)])(a)
        elif kind == 4:
            qc.ccx(a, b, c)
        else:
            qc.rz(float(rng.uniform(-np.pi, np.pi)), a)  # bound angle: a diagonal fixed gate
        if rng.random() < 0.3:
            qc.ry(float(rng.normal()) * params[rng.integers(4)] + 0.2, a)
    return qc


@pytest.mark.parametrize("num_qubits", [7, 8])
def test_monomial_fusion_above_dense_limit(num_qubits):
    rng = np.random.default_rng(31 * num_qubits)
    for _ in range(4):
        qc = monomial_circuit(num_qubits, 60, rng)
        obs = random_observable(num_qubits, rng)
        compiled = StatevectorEngine().compile(qc, obs)
        steps = compiled._steps
        rotations = sum(isinstance(s, _statevector._RotationStep) for s in steps)
        monomials = sum(isinstance(s, _statevector._MonomialStep) for s in steps)
        # Every run of fixed gates between rotations became a single gather-and-phase step.
        assert monomials <= rotations
        assert len(steps) == rotations + monomials
        values = rng.uniform(-np.pi, np.pi, size=(3, compiled.num_parameters))
        expected = reference_values(qc, obs, compiled.parameters, values)
        np.testing.assert_allclose(compiled.expectation(values), expected, rtol=0, atol=1e-10)
        value, grad = compiled.value_and_gradient(values, range(compiled.num_parameters))
        np.testing.assert_allclose(value, expected, rtol=0, atol=1e-10)
        fd = finite_difference(compiled, values, range(compiled.num_parameters))
        np.testing.assert_allclose(grad, fd, rtol=0, atol=1e-7)


def test_non_monomial_fixed_gates_above_dense_limit():
    rng = np.random.default_rng(5)
    params = ParameterVector("w", 3)
    qc = QuantumCircuit(8)
    qc.cx(0, 7)
    qc.h(3)  # not monomial: stays a tensor step between monomial runs
    qc.s(3)
    qc.ry(params[0], 3)
    qc.append(UnitaryGate(random_unitary(4, seed=9)), [6, 2])
    qc.ccx(1, 6, 4)
    qc.swap(4, 5)
    qc.rzz(2 * params[1] + 0.3, 4, 5)
    qc.append(UnitaryGate(random_unitary(8, seed=10)), [7, 0, 5])
    qc.cz(2, 3)
    qc.rx(params[2], 0)
    obs = random_observable(8, rng)
    compiled = StatevectorEngine().compile(qc, obs)
    kinds = {type(s) for s in compiled._steps}
    assert _statevector._TensorStep in kinds
    assert _statevector._MonomialStep in kinds
    values = rng.uniform(-np.pi, np.pi, size=(4, 3))
    expected = reference_values(qc, obs, compiled.parameters, values)
    value, grad = compiled.value_and_gradient(values, [0, 1, 2])
    np.testing.assert_allclose(value, expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(grad, finite_difference(compiled, values, [0, 1, 2]), atol=1e-7)


# --------------------------------------------------------------------------- batching


def test_chunking_gives_identical_results():
    rng = np.random.default_rng(11)
    qc = random_circuit(3, 20, rng)
    obs = random_observable(3, rng)
    x = rng.uniform(-3, 3, size=(10, 4))
    full = StatevectorEngine().compile(qc, obs)
    chunked = StatevectorEngine(max_batch_size=3).compile(qc, obs)
    np.testing.assert_allclose(chunked.expectation(x), full.expectation(x), atol=1e-13)
    v1, g1 = full.value_and_gradient(x, [0, 1, 2, 3])
    v2, g2 = chunked.value_and_gradient(x, [0, 1, 2, 3])
    np.testing.assert_allclose(v1, v2, atol=1e-13)
    np.testing.assert_allclose(g1, g2, atol=1e-13)
    assert full.usage == chunked.usage


def test_automatic_chunk_is_cache_friendly_and_capped():
    qc = QuantumCircuit(10)
    obs = SparsePauliOp("Z" * 10)
    small = StatevectorEngine().compile(QuantumCircuit(4), SparsePauliOp("ZZZZ"))
    large = StatevectorEngine().compile(qc, obs)
    huge = StatevectorEngine(max_qubits=22).compile(QuantumCircuit(22), SparsePauliOp("Z" * 22))
    assert small._chunk == _statevector._CACHE_AMPLITUDES // 2**4
    assert large._chunk == _statevector._CACHE_AMPLITUDES // 2**10
    assert huge._chunk == max(1, _statevector._AUTO_AMPLITUDES // 2**22)  # the memory cap wins
    assert StatevectorEngine(max_batch_size=5).compile(qc, obs)._chunk == 5


@pytest.mark.parametrize("num_qubits", [3, 8])
def test_chunk_size_independence_with_fixed_and_per_sample_columns(num_qubits):
    rng = np.random.default_rng(40 + num_qubits)
    qc = random_circuit(num_qubits, 50, rng, num_parameters=5)
    obs = random_observable(num_qubits, rng)
    parameters = tuple(qc.parameters)
    x = rng.uniform(-3, 3, size=(23, len(parameters)))
    x[:, 2:] = x[0, 2:]  # training-like: some columns identical across the batch
    wrt = list(range(len(parameters)))
    results = []
    for size in (None, 1, 4, 23, 100):
        compiled = StatevectorEngine(max_batch_size=size).compile(qc, obs, parameters)
        results.append((compiled.expectation(x), *compiled.value_and_gradient(x, wrt)))
    for other in results[1:]:
        for got, want in zip(other, results[0], strict=True):
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("num_qubits", [3, 7])
def test_batch_constant_angles_match_per_sample_path(num_qubits, monkeypatch):
    rng = np.random.default_rng(60 + num_qubits)
    qc = random_circuit(num_qubits, 40, rng, num_parameters=4)
    obs = random_observable(num_qubits, rng)
    parameters = tuple(qc.parameters)
    assert len(parameters) == 4
    compiled = StatevectorEngine().compile(qc, obs, parameters)
    x = rng.uniform(-3, 3, size=(9, 4))
    x[:, 1] = x[0, 1]
    x[:, 3] = x[0, 3]
    constant = _statevector._constant_columns(x)
    assert constant.tolist() == [False, True, False, True]
    fast = (compiled.expectation(x), *compiled.value_and_gradient(x, [0, 1, 2, 3]))
    monkeypatch.setattr(
        _statevector, "_constant_columns", lambda values: np.zeros(values.shape[1], dtype=bool)
    )
    slow = (compiled.expectation(x), *compiled.value_and_gradient(x, [0, 1, 2, 3]))
    for got, want in zip(fast, slow, strict=True):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
    expected = reference_values(qc, obs, compiled.parameters, x)
    np.testing.assert_allclose(fast[0], expected, rtol=0, atol=1e-10)


# --------------------------------------------------------------------------- batch collapse


def _qcnn_compiled(num_qubits, max_batch_size=None):
    qc, features, weights, obs = build_qcnn(num_qubits)
    params = [*features, *weights]
    engine = StatevectorEngine(max_batch_size=max_batch_size)
    return engine.compile(qc, obs, params), len(features), len(weights)


def _qcnn_values(rng, n_rows, n_features, n_weights):
    values = np.empty((n_rows, n_features + n_weights))
    values[:, :n_features] = rng.uniform(-3, 3, size=(n_rows, n_features))
    values[:, n_features:] = rng.normal(size=n_weights)
    return values


def _weighted(compiled, values, wrt, weights, mode, monkeypatch):
    """Weighted gradient with collapse forced on ("collapse") or off ("rows")."""
    factor = 0.0 if mode == "collapse" else 1e18
    monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", factor)
    return compiled.value_and_weighted_gradient(values, wrt, lambda out: weights)


def _collapse_used(compiled, values, wrt):
    position, needed = compiled._needed(tuple(wrt))
    return compiled._can_collapse(values, position, needed, _statevector._constant_columns(values))


@pytest.mark.parametrize("num_qubits", [3, 4, 5, 6, 7])
@pytest.mark.parametrize("max_batch_size", [1, 5, None])
def test_batch_collapse_matches_per_row_path(num_qubits, max_batch_size, monkeypatch):
    rng = np.random.default_rng(700 + num_qubits)
    compiled, n_features, n_weights = _qcnn_compiled(num_qubits, max_batch_size)
    wrt = list(range(n_features, n_features + n_weights))
    dim = 2**num_qubits
    for n_rows in (3, dim // 2 + 1, 2 * dim + 3):  # below and above the threshold
        values = _qcnn_values(rng, n_rows, n_features, n_weights)
        weights = rng.normal(size=n_rows)
        weights[rng.random(n_rows) < 0.2] = 0.0  # zeros as well as negative weights
        v1, g1 = _weighted(compiled, values, wrt, weights, "collapse", monkeypatch)
        v2, g2 = _weighted(compiled, values, wrt, weights, "rows", monkeypatch)
        np.testing.assert_array_equal(v1, v2)
        np.testing.assert_allclose(g1, g2, rtol=0, atol=1e-10)
        _, jac = compiled.value_and_gradient(values, wrt)
        np.testing.assert_allclose(g1, weights @ jac, rtol=0, atol=1e-10)


def test_batch_collapse_edge_weights(monkeypatch):
    rng = np.random.default_rng(710)
    compiled, n_features, n_weights = _qcnn_compiled(4)
    wrt = list(range(n_features, n_features + n_weights))
    values = _qcnn_values(rng, 40, n_features, n_weights)
    _, g = _weighted(compiled, values, wrt, np.zeros(40), "collapse", monkeypatch)
    np.testing.assert_array_equal(g, np.zeros(n_weights))
    # Identical rows give a rank-one density matrix: most eigenvalues are dropped.
    same = np.repeat(values[:1], 40, axis=0)
    weights = rng.normal(size=40)
    _, g1 = _weighted(compiled, same, wrt, weights, "collapse", monkeypatch)
    _, g2 = _weighted(compiled, same, wrt, weights, "rows", monkeypatch)
    np.testing.assert_allclose(g1, g2, rtol=0, atol=1e-10)
    # A subset of the weights, and no wrt at all.
    sub = wrt[1:4]
    _, g1 = _weighted(compiled, values, sub, weights, "collapse", monkeypatch)
    _, g2 = _weighted(compiled, values, sub, weights, "rows", monkeypatch)
    np.testing.assert_allclose(g1, g2, rtol=0, atol=1e-10)
    _, g = _weighted(compiled, values, [], weights, "collapse", monkeypatch)
    assert g.shape == (0,)


def test_batch_collapse_dispatch_rule(monkeypatch):
    rng = np.random.default_rng(711)
    compiled, n_features, n_weights = _qcnn_compiled(4)
    wrt = list(range(n_features, n_features + n_weights))
    monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", 2.0)
    small = _qcnn_values(rng, 2 * 16 - 1, n_features, n_weights)
    large = _qcnn_values(rng, 2 * 16, n_features, n_weights)
    assert not _collapse_used(compiled, small, wrt)
    assert _collapse_used(compiled, large, wrt)
    # Non-constant weight columns fall back.
    varying = large.copy()
    varying[:, n_features] = rng.normal(size=len(varying))
    assert not _collapse_used(compiled, varying, wrt)
    _, g1 = compiled.value_and_weighted_gradient(varying, wrt, lambda out: np.ones_like(out))
    _, jac = compiled.value_and_gradient(varying, wrt)
    np.testing.assert_allclose(g1, jac.sum(axis=0), rtol=0, atol=1e-10)
    # Feature columns constant too: still fine.
    assert _collapse_used(compiled, np.repeat(large[:1], 40, axis=0), wrt)


def test_batch_collapse_falls_back_for_reuploaded_data(monkeypatch):
    rng = np.random.default_rng(712)
    x = Parameter("x")
    w = ParameterVector("w", 2)
    obs = SparsePauliOp(["ZZI", "IXX"])
    qc = QuantumCircuit(3)
    qc.ry(x, 0)
    qc.ry(w[0], 1)
    qc.cx(0, 1)
    qc.rx(x, 2)  # data rotation after a trainable rotation
    qc.rzz(w[1], 1, 2)
    compiled = StatevectorEngine().compile(qc, obs, [x, *w])
    values = np.column_stack([rng.uniform(-3, 3, 50), np.full(50, 0.4), np.full(50, -0.7)])
    monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", 0.0)
    assert not _collapse_used(compiled, values, [1, 2])
    weights = rng.normal(size=50)
    v, g = compiled.value_and_weighted_gradient(values, [1, 2], lambda out: weights)
    v2, jac = compiled.value_and_gradient(values, [1, 2])
    np.testing.assert_array_equal(v, v2)
    np.testing.assert_allclose(g, weights @ jac, rtol=0, atol=1e-10)
    # With the data rotations before every trainable one, collapse applies and agrees.
    qc2 = QuantumCircuit(3)
    qc2.ry(x, 0)
    qc2.rx(x, 2)
    qc2.ry(w[0], 1)
    qc2.cx(0, 1)
    qc2.rzz(w[1], 1, 2)
    compiled2 = StatevectorEngine().compile(qc2, obs, [x, *w])
    assert _collapse_used(compiled2, values, [1, 2])
    _, g2 = compiled2.value_and_weighted_gradient(values, [1, 2], lambda out: weights)
    _, jac2 = compiled2.value_and_gradient(values, [1, 2])
    np.testing.assert_allclose(g2, weights @ jac2, rtol=0, atol=1e-10)


def test_batch_collapse_usage_matches_value_and_gradient(monkeypatch):
    rng = np.random.default_rng(713)
    compiled, n_features, n_weights = _qcnn_compiled(4)
    other, _, _ = _qcnn_compiled(4)
    wrt = list(range(n_features, n_features + n_weights))
    values = _qcnn_values(rng, 100, n_features, n_weights)
    monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", 0.0)
    assert _collapse_used(compiled, values, wrt)
    compiled.value_and_weighted_gradient(values, wrt, lambda out: np.ones_like(out))
    other.value_and_gradient(values, wrt)
    assert compiled.usage == other.usage
    assert compiled.usage.gradient_evaluations == 100
    v, g = compiled.value_and_weighted_gradient(values[:0], wrt, lambda out: out)
    assert v.shape == (0,)
    assert g.shape == (n_weights,)
    assert compiled.usage == other.usage


def test_row_weights_shape_is_checked():
    rng = np.random.default_rng(714)
    compiled, n_features, n_weights = _qcnn_compiled(3)
    values = _qcnn_values(rng, 10, n_features, n_weights)
    with pytest.raises(ValueError, match="row_weights"):
        compiled.value_and_weighted_gradient(values, [n_features], lambda out: np.ones(3))


# --------------------------------------------------------------------------- errors


def _single(gate):
    p, q = Parameter("p"), Parameter("q")
    qc = QuantumCircuit(2, 1)
    gate(qc, p, q)
    return qc


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda qc, p, q: qc.rx(p * q, 0), "exactly one"),
        (lambda qc, p, q: qc.rx(p**2, 0), "not an affine"),
        (lambda qc, p, q: qc.ry(p.sin(), 0), "not an affine"),
        (lambda qc, p, q: qc.crx(p, 0, 1), "'crx'"),
        (lambda qc, p, q: qc.u(p, 0, 0, 0), "'u'"),
        (lambda qc, p, q: qc.measure(0, 0), "non-unitary operation 'measure'"),
        (lambda qc, p, q: qc.reset(1), "non-unitary operation 'reset'"),
    ],
)
def test_not_supported(build, match):
    qc = _single(build)
    with pytest.raises(NotSupportedError, match=match):
        StatevectorEngine().compile(qc, SparsePauliOp("ZZ"))


def test_not_supported_messages_give_advice():
    qc = _single(lambda qc, p, q: qc.crx(p, 0, 1))
    with pytest.raises(NotSupportedError) as info:
        StatevectorEngine().compile(qc, SparsePauliOp("ZZ"))
    message = str(info.value)
    assert "Decompose" in message
    assert "spsa" in message
    assert "PrimitiveEngine" in message


def test_control_flow_not_supported():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(0)
    with pytest.raises(NotSupportedError, match="control-flow"):
        StatevectorEngine().compile(qc, SparsePauliOp("Z"))


def test_instruction_without_matrix_not_supported():
    qc = QuantumCircuit(1)
    qc.append(Initialize([0, 1]), [0])
    with pytest.raises(NotSupportedError, match="no unitary matrix"):
        StatevectorEngine().compile(qc, SparsePauliOp("Z"))


def test_too_many_qubits():
    qc = QuantumCircuit(3)
    with pytest.raises(NotSupportedError, match="max_qubits=2"):
        StatevectorEngine(max_qubits=2).compile(qc, SparsePauliOp("ZZZ"))
    StatevectorEngine(max_qubits=3).compile(qc, SparsePauliOp("ZZZ"))
    with pytest.raises(NotSupportedError, match="max_qubits=20"):
        StatevectorEngine().compile(QuantumCircuit(21), SparsePauliOp("Z" * 21))


def test_compile_input_errors():
    engine = StatevectorEngine()
    with pytest.raises(ValueError, match="at least one qubit"):
        engine.compile(QuantumCircuit(0), SparsePauliOp("Z"))
    with pytest.raises(ValueError, match="acts on 1 qubits"):
        engine.compile(QuantumCircuit(2), SparsePauliOp("Z"))
    with pytest.raises(TypeError, match="QuantumCircuit"):
        engine.compile(None, SparsePauliOp("Z"))


def test_engine_options():
    engine = StatevectorEngine(max_qubits=5, max_batch_size=8, backend="numpy")
    assert engine.exact is True
    assert repr(engine) == "StatevectorEngine(max_qubits=5, max_batch_size=8, backend='numpy')"
    with pytest.raises(ValueError, match="max_qubits"):
        StatevectorEngine(max_qubits=0)
    with pytest.raises(TypeError, match="max_batch_size"):
        StatevectorEngine(max_batch_size=1.5)
    qc = QuantumCircuit(1)
    compiled = engine.compile(qc, "X")
    assert compiled.supports_gradient
    assert compiled.num_qubits == 1
    assert compiled.circuit is qc
    assert compiled.observable == SparsePauliOp("X")


def test_usage_is_exact_under_threads():
    theta = Parameter("t")
    qc = QuantumCircuit(1)
    qc.ry(theta, 0)
    compiled = StatevectorEngine().compile(qc, "Z")
    values = np.linspace(0.0, 1.0, 5).reshape(-1, 1)
    n_calls = 200
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: compiled.expectation(values), range(n_calls)))
        list(pool.map(lambda _: compiled.value_and_gradient(values, [0]), range(n_calls)))
    assert compiled.usage == ResourceUsage(
        expectation_evaluations=2 * n_calls * 5,
        gradient_evaluations=n_calls * 5,
        circuit_executions=n_calls * 5 * (1 + 1 + 2),
    )


# --------------------------------------------------------------------------- several observables


def z_label(num_qubits, qubit):
    return "I" * (num_qubits - 1 - qubit) + "Z" + "I" * qubit


def multi_observables(kind, count, num_qubits):
    """``count`` observables: single-Z on distinct qubits, or with an X-type one (2 bases)."""
    obs = [SparsePauliOp(z_label(num_qubits, q)) for q in range(count)]
    if kind == "mixed":
        labels = ["I" * (num_qubits - 1) + "X", "Z" + "I" * (num_qubits - 1)]
        obs[-1] = SparsePauliOp(labels, [0.7, -0.3])
    return obs


MULTI_CASES = [("z", 1), ("z", 2), ("z", 3), ("mixed", 2), ("mixed", 3)]


def check_multi_against_singles(engine, qc, observables, values, atol, expected_bases):
    """A sequence compile equals separate single compiles, and weighted gradients match."""
    k_out = len(observables)
    multi = engine.compile(qc, observables)
    singles = [engine.compile(qc, o) for o in observables]
    n_params = multi.num_parameters
    wrt = list(range(n_params))
    assert multi.n_outputs == k_out
    assert multi.n_bases == expected_bases
    assert all(c.n_outputs is None and c.n_bases == 1 for c in singles)
    n = values.shape[0]
    expectation = multi.expectation(values)
    assert expectation.shape == (n, k_out)
    value, jac = multi.value_and_gradient(values, wrt)
    assert value.shape == (n, k_out)
    assert jac.shape == (n, k_out, n_params)
    rng = np.random.default_rng(12345)
    weights = rng.normal(size=(n, k_out))
    seen = []
    out, weighted = multi.value_and_weighted_gradient(
        values, wrt, lambda v: seen.append(v.shape) or weights
    )
    assert seen == [(n, k_out)]
    np.testing.assert_allclose(out, value, rtol=0, atol=atol)
    expected_weighted = np.zeros(n_params)
    for k, single in enumerate(singles):
        np.testing.assert_allclose(expectation[:, k], single.expectation(values), rtol=0, atol=atol)
        v, g = single.value_and_gradient(values, wrt)
        np.testing.assert_allclose(value[:, k], v, rtol=0, atol=atol)
        np.testing.assert_allclose(jac[:, k], g, rtol=0, atol=atol)
        expected_weighted += weights[:, k] @ g
    np.testing.assert_allclose(weighted, expected_weighted, rtol=0, atol=10 * atol)

    # Finite differences of sum_ik c_ik <O_k>_i.
    def total(x):
        return float(np.sum(weights * multi.expectation(x)))

    fd = np.empty(n_params)
    for j in range(n_params):
        e = np.zeros(n_params)
        e[j] = 1e-5
        fd[j] = (total(values + e) - total(values - e)) / 2e-5
    np.testing.assert_allclose(weighted, fd, rtol=0, atol=1e-6)
    return multi


@pytest.mark.parametrize(("kind", "count"), MULTI_CASES)
def test_statevector_sequence_matches_single_compiles(kind, count):
    rng = np.random.default_rng(900 + count)
    qc = random_circuit(4, 14, rng, num_parameters=3)
    values = rng.uniform(-2, 2, size=(6, len(qc.parameters)))
    obs = multi_observables(kind, count, 4)
    check_multi_against_singles(
        StatevectorEngine(), qc, obs, values, 1e-12, 2 if kind == "mixed" else 1
    )


def test_statevector_sequence_chunking_and_constant_columns():
    rng = np.random.default_rng(910)
    qc = random_circuit(3, 14, rng, num_parameters=3)
    obs = multi_observables("z", 3, 3)
    x = rng.uniform(-2, 2, size=(9, len(qc.parameters)))
    x[:, 1] = x[0, 1]
    whole = StatevectorEngine().compile(qc, obs)
    chunked = StatevectorEngine(max_batch_size=2).compile(qc, obs)
    np.testing.assert_allclose(whole.expectation(x), chunked.expectation(x), rtol=0, atol=1e-13)
    weights = rng.normal(size=(9, 3))
    wrt = list(range(x.shape[1]))
    a = whole.value_and_weighted_gradient(x, wrt, lambda v: weights)
    b = chunked.value_and_weighted_gradient(x, wrt, lambda v: weights)
    np.testing.assert_allclose(a[1], b[1], rtol=0, atol=1e-12)


@pytest.mark.parametrize("kind", ["z", "mixed"])
@pytest.mark.parametrize("num_qubits", [3, 5])
def test_batch_collapse_with_sequence_matches_per_row(num_qubits, kind, monkeypatch):
    rng = np.random.default_rng(920 + num_qubits)
    qc, features, weight_params, _ = build_qcnn(num_qubits)
    params = [*features, *weight_params]
    obs = multi_observables(kind, 3, num_qubits)
    compiled = StatevectorEngine().compile(qc, obs, params)
    n_features, n_weights = len(features), len(weight_params)
    wrt = list(range(n_features, n_features + n_weights))
    n_rows = 6 * 2**num_qubits
    values = _qcnn_values(rng, n_rows, n_features, n_weights)
    weights = rng.normal(size=(n_rows, 3))
    weights[rng.random(n_rows) < 0.2] = 0.0
    monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", 0.0)
    assert _collapse_used(compiled, values, wrt)
    v1, g1 = compiled.value_and_weighted_gradient(values, wrt, lambda out: weights)
    monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", 1e18)
    v2, g2 = compiled.value_and_weighted_gradient(values, wrt, lambda out: weights)
    np.testing.assert_array_equal(v1, v2)
    np.testing.assert_allclose(g1, g2, rtol=0, atol=1e-10)
    _, jac = compiled.value_and_gradient(values, wrt)
    np.testing.assert_allclose(g1, np.einsum("nk,nkg->g", weights, jac), rtol=0, atol=1e-10)


def test_collapse_threshold_scales_with_the_number_of_outputs(monkeypatch):
    qc, features, weight_params, _ = build_qcnn(3)
    multi = StatevectorEngine().compile(
        qc, multi_observables("z", 3, 3), [*features, *weight_params]
    )
    n_features, n_weights = len(features), len(weight_params)
    wrt = list(range(n_features, n_features + n_weights))
    rng = np.random.default_rng(930)
    calls = []
    monkeypatch.setattr(
        type(multi),
        "_collapsed_gradient",
        lambda self, *a, **k: calls.append(1) or np.zeros(len(wrt)),
    )
    ratio = _statevector._COLLAPSE_ROWS_PER_AMPLITUDE
    # Enough rows for one output, not for three (threshold (K + 1) / 2 = 2x): per-row path.
    values = _qcnn_values(rng, int(ratio * 8) + 8, n_features, n_weights)
    multi.value_and_weighted_gradient(values, wrt, lambda out: np.ones_like(out))
    assert calls == []
    values = _qcnn_values(rng, int(ratio * 8 * 2) + 8, n_features, n_weights)
    multi.value_and_weighted_gradient(values, wrt, lambda out: np.ones_like(out))
    assert len(calls) == 3  # one collapse per output


def test_statevector_sequence_usage_and_cost_previews():
    w = ParameterVector("w", 2)
    qc = QuantumCircuit(3)
    qc.rx(w[0], 0)
    qc.ry(w[0], 1)
    qc.rzz(w[1], 0, 1)
    single = StatevectorEngine().compile(qc, SparsePauliOp("IIZ"))
    one_basis = StatevectorEngine().compile(qc, multi_observables("z", 3, 3))
    two_bases = StatevectorEngine().compile(qc, multi_observables("mixed", 3, 3))
    assert (single.n_bases, one_basis.n_bases, two_bases.n_bases) == (1, 1, 2)
    assert single.n_outputs is None
    assert one_basis.n_outputs == 3
    for compiled, bases, outs in ((single, 1, 1), (one_basis, 1, 3), (two_bases, 2, 3)):
        assert compiled.execution_cost(4) == 4 * bases
        compiled.expectation(np.zeros((4, 2)))
        assert compiled.usage == ResourceUsage(4 * outs, 0, 4 * bases)
        for wrt in ([0], [0, 1], []):
            for weighted in (False, True):
                cost = compiled.execution_cost(5, gradient=True, wrt=wrt)
                before = compiled.usage.copy()
                if weighted:
                    compiled.value_and_weighted_gradient(
                        np.zeros((5, 2)), wrt, lambda v: np.ones_like(v)
                    )
                else:
                    compiled.value_and_gradient(np.zeros((5, 2)), wrt)
                now = compiled.usage
                assert now.circuit_executions - before.circuit_executions == cost
                assert now.gradient_evaluations - before.gradient_evaluations == 5 * outs
                assert now.expectation_evaluations - before.expectation_evaluations == 5 * outs
    # Single-observable counts are exactly the old ones (no basis counting): G = 2, 3, 0 shifted.
    expected = 4 + 5 * (5 + 7 + 1) * 2
    assert single.usage == ResourceUsage(4 + 5 * 3 * 2, 5 * 3 * 2, expected)
    assert two_bases.execution_cost(0) == 0


def test_statevector_sequence_empty_inputs_and_shapes():
    w = Parameter("w")
    qc = QuantumCircuit(2)
    qc.ry(w, 0)
    compiled = StatevectorEngine().compile(qc, [SparsePauliOp("IZ"), SparsePauliOp("ZI")])
    assert compiled.expectation(np.zeros((0, 1))).shape == (0, 2)
    value, jac = compiled.value_and_gradient(np.zeros((0, 1)), [0])
    assert value.shape == (0, 2)
    assert jac.shape == (0, 2, 1)
    value, grad = compiled.value_and_weighted_gradient(np.zeros((0, 1)), [0], lambda v: v)
    assert value.shape == (0, 2)
    assert grad.shape == (1,)
    assert compiled.usage == ResourceUsage()
    # A one-element sequence still has an output axis; a tuple works like a list.
    one = StatevectorEngine().compile(qc, (SparsePauliOp("IZ"),))
    assert one.n_outputs == 1
    assert one.expectation(np.zeros((3, 1))).shape == (3, 1)


def test_statevector_sequence_validation():
    w = Parameter("w")
    qc = QuantumCircuit(2)
    qc.ry(w, 0)
    engine = StatevectorEngine()
    with pytest.raises(ValueError, match="empty sequence"):
        engine.compile(qc, [])
    with pytest.raises(ValueError, match="empty sequence"):
        engine.compile(qc, ())
    with pytest.raises(ValueError, match="qubits"):
        engine.compile(qc, [SparsePauliOp("IZ"), SparsePauliOp("Z")])
    with pytest.raises(TypeError, match="SparsePauliOp"):
        engine.compile(qc, [SparsePauliOp("IZ"), 3])
    compiled = engine.compile(qc, [SparsePauliOp("IZ"), SparsePauliOp("ZI")])
    with pytest.raises(ValueError, match=r"row_weights.*\(4, 2\)"):
        compiled.value_and_weighted_gradient(np.zeros((4, 1)), [0], lambda v: np.ones(4))
    with pytest.raises(ValueError, match="row_weights"):
        compiled.value_and_weighted_gradient(np.zeros((4, 1)), [0], lambda v: np.ones((4, 3)))
