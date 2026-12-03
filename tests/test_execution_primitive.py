"""Tests for PrimitiveEngine (batched parameter shift on BaseEstimatorV2 primitives)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit.circuit import Parameter, ParameterVector, QuantumCircuit
from qiskit.primitives import BaseEstimatorV2, StatevectorEstimator
from qiskit.primitives.containers.estimator_pub import EstimatorPub
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager

from qascade.exceptions import NotSupportedError
from qascade.execution import PrimitiveEngine, ResourceUsage, StatevectorEngine
from tests.test_execution_statevector import (
    random_circuit,
    random_observable,
    reference_values,
)


class CountingEstimator(BaseEstimatorV2):
    """Wraps an estimator and records every call."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = []  # one dict per run() call

    def run(self, pubs, *, precision=None):
        pubs = list(pubs)
        coerced = [EstimatorPub.coerce(pub) for pub in pubs]
        self.calls.append(
            {
                "precision": precision,
                "tuple_lengths": [len(pub) for pub in pubs],
                "sizes": [math.prod(pub.shape) for pub in coerced],
                "num_parameters": [pub.circuit.num_parameters for pub in coerced],
            }
        )
        if precision is None:
            return self.inner.run(pubs)
        return self.inner.run(pubs, precision=precision)

    @property
    def total_sets(self):
        return sum(sum(call["sizes"]) for call in self.calls)


class TruncatingEstimator(BaseEstimatorV2):
    """A broken estimator that returns one value fewer than requested."""

    def run(self, pubs, *, precision=None):
        size = math.prod(EstimatorPub.coerce(pubs[0]).shape)
        data = SimpleNamespace(evs=np.zeros(size - 1))
        return SimpleNamespace(result=lambda: [SimpleNamespace(data=data)])


class IdentityPassManager:
    def run(self, circuit):
        return circuit


class ParameterAddingPassManager:
    def run(self, circuit):
        out = circuit.copy()
        out.rz(Parameter("intruder"), 0)
        return out


def _shared_circuit():
    w = ParameterVector("w", 3)
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.ry(w[0], 0)
    qc.rx(2 * w[1] - 0.3, 1)
    qc.cx(0, 1)
    qc.rzz(w[0], 1, 2)
    qc.ryy(-w[2], 0, 2)
    qc.rzx(0.5 * w[1], 2, 0)
    qc.p(w[0] + 1.0, 2)
    qc.rxx(w[2], 0, 1)
    obs = SparsePauliOp(["ZIX", "IYI", "XXZ", "III"], [0.6, -0.8, 0.4, 0.1])
    return qc, obs


# --------------------------------------------------------------------------- exact agreement


@pytest.mark.parametrize("num_qubits", [1, 2, 3, 4])
def test_matches_statevector_engine(num_qubits):
    rng = np.random.default_rng(300 + num_qubits)
    for _ in range(3):
        qc = random_circuit(num_qubits, int(rng.integers(5, 20)), rng)
        obs = random_observable(num_qubits, rng)
        exact = StatevectorEngine().compile(qc, obs)
        primitive = PrimitiveEngine(StatevectorEstimator()).compile(qc, obs)
        assert primitive.parameters == exact.parameters
        values = rng.uniform(-np.pi, np.pi, size=(3, exact.num_parameters))
        wrt = list(range(exact.num_parameters))
        np.testing.assert_allclose(
            primitive.expectation(values), exact.expectation(values), rtol=0, atol=1e-10
        )
        v1, g1 = primitive.value_and_gradient(values, wrt)
        v2, g2 = exact.value_and_gradient(values, wrt)
        np.testing.assert_allclose(v1, v2, rtol=0, atol=1e-10)
        np.testing.assert_allclose(g1, g2, rtol=0, atol=1e-9)
        assert primitive.usage == exact.usage


def test_shared_parameters_wrt_subsets_and_explicit_order():
    qc, obs = _shared_circuit()
    w = list(qc.parameters)
    order = [w[2], w[0], w[1]]
    rng = np.random.default_rng(1)
    x = rng.uniform(-3, 3, size=(4, 3))
    exact = StatevectorEngine().compile(qc, obs, parameters=order)
    primitive = PrimitiveEngine(StatevectorEstimator()).compile(qc, obs, parameters=order)
    _, full = exact.value_and_gradient(x, [0, 1, 2])
    for wrt in ([1], [2, 0], [0, 1, 2], []):
        v, g = primitive.value_and_gradient(x, wrt)
        np.testing.assert_allclose(g, full[:, wrt], atol=1e-9)
        np.testing.assert_allclose(v, exact.expectation(x), atol=1e-10)


def test_weighted_gradient_default_implementation():
    qc, obs = _shared_circuit()
    rng = np.random.default_rng(2)
    x = rng.uniform(-3, 3, size=(5, 3))
    weights = rng.normal(size=5)
    primitive = PrimitiveEngine(StatevectorEstimator()).compile(qc, obs)
    reference = PrimitiveEngine(StatevectorEstimator()).compile(qc, obs)
    value, grad = primitive.value_and_weighted_gradient(x, [0, 2], lambda out: weights)
    v2, jac = reference.value_and_gradient(x, [0, 2])
    np.testing.assert_allclose(value, v2, atol=1e-12)
    np.testing.assert_allclose(grad, weights @ jac, atol=1e-12)
    assert primitive.usage == reference.usage


# --------------------------------------------------------------------------- accounting


def test_parameter_sets_sent_equal_circuit_executions():
    qc, obs = _shared_circuit()  # w0: 3 occurrences, w1: 2, w2: 2
    counter = CountingEstimator(StatevectorEstimator())
    compiled = PrimitiveEngine(counter).compile(qc, obs)
    x = np.random.default_rng(2).uniform(-2, 2, size=(5, 3))
    compiled.expectation(x)
    assert counter.total_sets == compiled.usage.circuit_executions == 5
    compiled.value_and_gradient(x, [0])
    assert compiled.usage.circuit_executions == 5 + 5 * (1 + 2 * 3)
    compiled.value_and_gradient(x[:2], [1, 2])
    assert compiled.usage.circuit_executions == 40 + 2 * (1 + 2 * 4)
    compiled.value_and_gradient(x[:1], [])
    assert compiled.usage == ResourceUsage(5 + 5 + 2 + 1, 5 + 2 + 1, 58 + 1)
    assert counter.total_sets == compiled.usage.circuit_executions
    # One PUB per run, with no per-PUB precision; no precision argument by default.
    for call in counter.calls:
        assert call["tuple_lengths"] == [3]
        assert call["precision"] is None
        assert call["num_parameters"] == [7]  # one internal parameter per rotation occurrence
    # Matches the statevector engine's accounting exactly.
    exact = StatevectorEngine().compile(qc, obs)
    exact.expectation(x)
    exact.value_and_gradient(x, [0])
    exact.value_and_gradient(x[:2], [1, 2])
    exact.value_and_gradient(x[:1], [])
    assert exact.usage == compiled.usage


def test_chunking_by_max_batch_size():
    qc, obs = _shared_circuit()
    x = np.random.default_rng(3).uniform(-2, 2, size=(3, 3))
    counter = CountingEstimator(StatevectorEstimator())
    chunked = PrimitiveEngine(counter, max_batch_size=4).compile(qc, obs)
    reference = PrimitiveEngine(StatevectorEstimator()).compile(qc, obs)
    v1, g1 = chunked.value_and_gradient(x, [0, 1, 2])
    v2, g2 = reference.value_and_gradient(x, [0, 1, 2])
    np.testing.assert_allclose(v1, v2, atol=1e-12)
    np.testing.assert_allclose(g1, g2, atol=1e-12)
    total = 3 * (1 + 2 * 7)
    assert counter.total_sets == total == chunked.usage.circuit_executions
    sizes = [call["sizes"][0] for call in counter.calls]
    assert len(sizes) == math.ceil(total / 4)
    assert all(size <= 4 for size in sizes)
    assert all(len(call["sizes"]) == 1 for call in counter.calls)
    counter.calls.clear()
    np.testing.assert_allclose(chunked.expectation(x), v2, atol=1e-12)
    assert [call["sizes"][0] for call in counter.calls] == [3]


def test_precision_is_passed_at_run_level_only():
    qc, obs = _shared_circuit()
    counter = CountingEstimator(StatevectorEstimator(seed=7))
    engine = PrimitiveEngine(counter, precision=0.02, max_batch_size=10)
    compiled = engine.compile(qc, obs)
    x = np.random.default_rng(4).uniform(-2, 2, size=(6, 3))
    noisy = compiled.expectation(x)
    compiled.value_and_gradient(x[:2], [0])
    assert counter.calls
    for call in counter.calls:
        assert call["precision"] == 0.02
        assert call["tuple_lengths"] == [3]
    exact = StatevectorEngine().compile(qc, obs).expectation(x)
    assert np.max(np.abs(noisy - exact)) < 6 * 0.02
    assert np.max(np.abs(noisy - exact)) > 0  # noise was actually added
    assert not engine.exact


# --------------------------------------------------------------------------- unsupported gates


def test_controlled_rotation_expectation_only():
    p = Parameter("p")
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.crx(p, 0, 1)
    qc.ry(p, 1)
    obs = SparsePauliOp(["ZZ", "IX", "YI"], [1.0, 0.5, 0.25])
    compiled = PrimitiveEngine(StatevectorEstimator()).compile(qc, obs)
    assert not compiled.supports_gradient
    x = np.array([[0.3], [1.7]])
    np.testing.assert_allclose(
        compiled.expectation(x), reference_values(qc, obs, compiled.parameters, x), atol=1e-12
    )
    before = compiled.usage.copy()
    with pytest.raises(NotSupportedError) as info:
        compiled.value_and_gradient(x, [0])
    message = str(info.value)
    assert "'crx'" in message
    assert "spsa" in message
    assert compiled.usage == before


@pytest.mark.parametrize("angle", [lambda p, q: p * q, lambda p, q: p**2 + q])
def test_non_affine_expectation_binds_by_name(angle):
    # Without a gradient rewrite the original circuit is sent; columns are bound by name.
    p, q = Parameter("p"), Parameter("q")
    qc = QuantumCircuit(2)
    qc.rx(angle(p, q), 0)
    qc.cx(0, 1)
    qc.ry(q, 1)
    obs = SparsePauliOp(["ZI", "XZ"], [0.7, 0.3])
    compiled = PrimitiveEngine(StatevectorEstimator()).compile(qc, obs, parameters=[q, p])
    x = np.array([[0.4, 1.3], [-1.0, 0.2]])
    np.testing.assert_allclose(
        compiled.expectation(x), reference_values(qc, obs, [q, p], x), atol=1e-12
    )
    with pytest.raises(NotSupportedError, match=r"not an affine|exactly one"):
        compiled.value_and_gradient(x, [1])


# --------------------------------------------------------------------------- pass managers


def test_pass_manager_layout_and_name_binding():
    qc, obs = _shared_circuit()
    backend = GenericBackendV2(num_qubits=5, seed=11)
    pm = generate_preset_pass_manager(optimization_level=2, backend=backend, seed_transpiler=5)
    w = list(qc.parameters)
    order = [w[1], w[2], w[0]]
    counter = CountingEstimator(StatevectorEstimator())
    compiled = PrimitiveEngine(counter, pass_manager=pm).compile(qc, obs, parameters=order)
    assert compiled.isa_circuit.num_qubits == 5
    assert compiled.isa_observable.num_qubits == 5
    assert compiled.circuit is qc
    exact = StatevectorEngine().compile(qc, obs, parameters=order)
    x = np.random.default_rng(5).uniform(-3, 3, size=(4, 3))
    np.testing.assert_allclose(compiled.expectation(x), exact.expectation(x), atol=1e-9)
    v1, g1 = compiled.value_and_gradient(x, [2, 0])
    v2, g2 = exact.value_and_gradient(x, [2, 0])
    np.testing.assert_allclose(v1, v2, atol=1e-9)
    np.testing.assert_allclose(g1, g2, atol=1e-9)
    assert counter.total_sets == compiled.usage.circuit_executions == exact.usage.circuit_executions


def test_pass_manager_without_gradient_support():
    p, q = Parameter("p"), Parameter("q")
    qc = QuantumCircuit(2)
    qc.ry(q, 0)
    qc.crz(p, 0, 1)
    qc.h(1)
    qc.rx(p, 1)
    obs = SparsePauliOp(["XZ", "ZI"], [0.5, -0.4])
    backend = GenericBackendV2(num_qubits=4, seed=2)
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=1)
    compiled = PrimitiveEngine(StatevectorEstimator(), pass_manager=pm).compile(
        qc, obs, parameters=[q, p]
    )
    x = np.array([[0.2, 1.1], [2.0, -0.5]])
    np.testing.assert_allclose(
        compiled.expectation(x), reference_values(qc, obs, [q, p], x), atol=1e-9
    )


def test_duck_typed_pass_manager_without_layout():
    qc, obs = _shared_circuit()
    compiled = PrimitiveEngine(StatevectorEstimator(), pass_manager=IdentityPassManager()).compile(
        qc, obs
    )
    assert compiled.isa_circuit.layout is None
    assert compiled.isa_observable == compiled.observable
    x = np.array([[0.1, 0.2, 0.3]])
    np.testing.assert_allclose(
        compiled.expectation(x), StatevectorEngine().compile(qc, obs).expectation(x), atol=1e-12
    )


def test_pass_manager_must_not_add_parameters():
    qc, obs = _shared_circuit()
    engine = PrimitiveEngine(StatevectorEstimator(), pass_manager=ParameterAddingPassManager())
    with pytest.raises(ValueError, match="intruder"):
        engine.compile(qc, obs)


# --------------------------------------------------------------------------- edge cases


def test_zero_parameter_circuit_broadcasts_observable():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    obs = SparsePauliOp(["XX", "ZI"], [1.0, 0.5])
    counter = CountingEstimator(StatevectorEstimator())
    compiled = PrimitiveEngine(counter, max_batch_size=2).compile(qc, obs)
    np.testing.assert_allclose(compiled.expectation(np.zeros((3, 0))), [1.0] * 3, atol=1e-12)
    value, grad = compiled.value_and_gradient(np.zeros((2, 0)), [])
    np.testing.assert_allclose(value, [1.0, 1.0], atol=1e-12)
    assert grad.shape == (2, 0)
    assert counter.total_sets == compiled.usage.circuit_executions == 5
    assert all(call["num_parameters"] == [0] for call in counter.calls)


def test_parameter_only_in_global_phase():
    p, q = Parameter("p"), Parameter("q")
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(0 * q + 0.4, 0)  # constant angle although q appears: a fixed gate
    qc.global_phase = p
    compiled = PrimitiveEngine(StatevectorEstimator()).compile(qc, SparsePauliOp("X"))
    assert compiled.supports_gradient
    assert compiled.isa_circuit.num_parameters == 0
    x = np.array([[0.3, 0.9], [1.0, -2.0]])
    value, grad = compiled.value_and_gradient(x, [0, 1])
    np.testing.assert_allclose(value, np.cos(0.4), atol=1e-12)
    np.testing.assert_allclose(grad, 0.0, atol=1e-12)
    assert compiled.usage.circuit_executions == 2


def test_single_sample():
    qc, obs = _shared_circuit()
    x = np.array([[0.5, -0.5, 1.5]])
    v1, g1 = PrimitiveEngine(StatevectorEstimator()).compile(qc, obs).value_and_gradient(x, [1])
    v2, g2 = StatevectorEngine().compile(qc, obs).value_and_gradient(x, [1])
    assert v1.shape == (1,)
    assert g1.shape == (1, 1)
    np.testing.assert_allclose(g1, g2, atol=1e-9)
    np.testing.assert_allclose(v1, v2, atol=1e-10)


def test_wrong_result_size_is_detected():
    qc, obs = _shared_circuit()
    compiled = PrimitiveEngine(TruncatingEstimator()).compile(qc, obs)
    with pytest.raises(RuntimeError, match="returned 1 expectation values for a PUB of 2"):
        compiled.expectation(np.zeros((2, 3)))
    assert compiled.usage == ResourceUsage()


def test_exact_property():
    assert PrimitiveEngine(StatevectorEstimator()).exact
    assert PrimitiveEngine(StatevectorEstimator(), precision=0.0).exact
    assert not PrimitiveEngine(StatevectorEstimator(), precision=0.01).exact
    assert not PrimitiveEngine(StatevectorEstimator(default_precision=0.01)).exact
    assert PrimitiveEngine(StatevectorEstimator(default_precision=0.01), precision=0).exact
    assert not PrimitiveEngine(CountingEstimator(StatevectorEstimator())).exact


def test_constructor_validation():
    with pytest.raises(TypeError, match="BaseEstimatorV2"):
        PrimitiveEngine(StatevectorEngine())
    with pytest.raises(TypeError, match="run"):
        PrimitiveEngine(StatevectorEstimator(), pass_manager=object())
    with pytest.raises(ValueError, match="precision"):
        PrimitiveEngine(StatevectorEstimator(), precision=-0.1)
    with pytest.raises(ValueError, match="precision"):
        PrimitiveEngine(StatevectorEstimator(), precision=float("nan"))
    with pytest.raises(TypeError, match="precision"):
        PrimitiveEngine(StatevectorEstimator(), precision="0.1")
    with pytest.raises(TypeError, match="precision"):
        PrimitiveEngine(StatevectorEstimator(), precision=True)
    with pytest.raises(ValueError, match="max_batch_size"):
        PrimitiveEngine(StatevectorEstimator(), max_batch_size=0)
    engine = PrimitiveEngine(StatevectorEstimator(), precision=1, max_batch_size=np.int64(5))
    assert engine.precision == 1.0
    assert engine.max_batch_size == 5
    assert "StatevectorEstimator" in repr(engine)
    with pytest.raises(ValueError, match="acts on 1 qubits"):
        engine.compile(QuantumCircuit(2), SparsePauliOp("Z"))


# --------------------------------------------------------------------------- Aer and fake backends


@pytest.mark.aer
def test_aer_estimator_matches_exact():
    aer = pytest.importorskip("qiskit_aer.primitives")
    qc, obs = _shared_circuit()
    x = np.random.default_rng(6).uniform(-2, 2, size=(4, 3))
    counter = CountingEstimator(aer.EstimatorV2())
    engine = PrimitiveEngine(counter, max_batch_size=16)
    assert not engine.exact
    compiled = engine.compile(qc, obs)
    exact = StatevectorEngine().compile(qc, obs)
    v1, g1 = compiled.value_and_gradient(x, [0, 1, 2])
    v2, g2 = exact.value_and_gradient(x, [0, 1, 2])
    np.testing.assert_allclose(v1, v2, atol=1e-9)
    np.testing.assert_allclose(g1, g2, atol=1e-9)
    assert counter.total_sets == compiled.usage.circuit_executions == exact.usage.circuit_executions


@pytest.mark.aer
def test_aer_zero_parameter_circuit():
    aer = pytest.importorskip("qiskit_aer.primitives")
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    compiled = PrimitiveEngine(aer.EstimatorV2()).compile(qc, SparsePauliOp("XX"))
    np.testing.assert_allclose(compiled.expectation(np.zeros((3, 0))), 1.0, atol=1e-9)


@pytest.mark.aer
@pytest.mark.ibm
def test_noisy_fake_backend_statistical_agreement():
    aer = pytest.importorskip("qiskit_aer.primitives")
    fake_provider = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
    backend = fake_provider.FakeManilaV2()
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0)
    estimator = aer.EstimatorV2.from_backend(
        backend, options={"run_options": {"seed_simulator": 1234}}
    )
    w = ParameterVector("w", 3)
    qc = QuantumCircuit(2)
    qc.ry(w[0], 0)
    qc.ry(w[1], 1)
    qc.cx(0, 1)
    qc.rz(w[2], 1)
    qc.rx(w[0] + 0.2, 1)
    obs = SparsePauliOp(["ZI", "IZ", "XX"], [0.5, 0.5, 0.3])
    engine = PrimitiveEngine(estimator, pass_manager=pm, precision=0.01)
    assert not engine.exact
    compiled = engine.compile(qc, obs)
    assert compiled.isa_circuit.num_qubits == backend.num_qubits
    x = np.random.default_rng(0).uniform(-2, 2, size=(6, 3))
    value, grad = compiled.value_and_gradient(x, [0, 1, 2])
    exact_value, exact_grad = StatevectorEngine().compile(qc, obs).value_and_gradient(x, [0, 1, 2])
    # Device noise biases values by about 0.01 here and precision=0.01 adds Gaussian noise of
    # that size; 0.08 leaves a wide margin while still catching wrong bindings or layouts.
    assert np.max(np.abs(value - exact_value)) < 0.08
    assert np.max(np.abs(grad - exact_grad)) < 0.08
    assert np.corrcoef(grad.ravel(), exact_grad.ravel())[0, 1] > 0.95
    assert compiled.usage.circuit_executions == 6 * (1 + 2 * 4)
