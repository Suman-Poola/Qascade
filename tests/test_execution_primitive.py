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
    MULTI_CASES,
    check_multi_against_singles,
    multi_observables,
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


# --------------------------------------------------------------------------- transpilation cache


class CountingPassManager:
    """Wraps a pass manager and counts the transpilations."""

    def __init__(self, inner):
        self.inner = inner
        self.runs = 0

    def run(self, circuit):
        self.runs += 1
        return self.inner.run(circuit)


def _generic_pass_manager(seed=0):
    backend = GenericBackendV2(num_qubits=3, seed=seed)
    return CountingPassManager(
        generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0)
    )


@pytest.fixture(autouse=True)
def _fresh_transpile_cache():
    from qascade.execution._primitive import clear_transpile_cache

    clear_transpile_cache()
    yield
    clear_transpile_cache()


@pytest.mark.aer
def test_cache_hit_equals_fresh_compile_on_aer():
    aer = pytest.importorskip("qiskit_aer.primitives")
    qc, obs = _shared_circuit()
    pm = _generic_pass_manager()
    engine = PrimitiveEngine(aer.EstimatorV2(), pass_manager=pm)
    first = engine.compile(qc, obs)
    second = engine.compile(qc, obs)
    assert pm.runs == 1
    assert second.isa_circuit == first.isa_circuit
    assert second.isa_circuit is not first.isa_circuit
    assert second.isa_circuit.layout == first.isa_circuit.layout
    assert second.isa_observable == first.isa_observable
    # The cache never shares mutable state: changing one result leaves the next unchanged.
    second.isa_circuit.h(0)
    assert engine.compile(qc, obs).isa_circuit == first.isa_circuit
    # A fresh transpile (cache cleared) gives the same values and gradients.
    from qascade.execution._primitive import clear_transpile_cache

    clear_transpile_cache()
    fresh = engine.compile(qc, obs)
    assert pm.runs == 2
    x = np.random.default_rng(8).uniform(-2, 2, size=(3, 3))
    for compiled in (first, engine.compile(qc, obs)):
        v1, g1 = compiled.value_and_gradient(x, [0, 1, 2])
        v2, g2 = fresh.value_and_gradient(x, [0, 1, 2])
        np.testing.assert_allclose(v1, v2, atol=1e-9)
        np.testing.assert_allclose(g1, g2, atol=1e-9)


def test_cache_is_shared_across_engines_with_one_pass_manager():
    qc, obs = _shared_circuit()
    pm = _generic_pass_manager()
    PrimitiveEngine(StatevectorEstimator(), pass_manager=pm).compile(qc, obs)
    PrimitiveEngine(StatevectorEstimator(), pass_manager=pm, precision=0.01).compile(qc, obs)
    assert pm.runs == 1


def test_different_pass_managers_and_circuits_never_share_entries():
    qc, obs = _shared_circuit()
    pm_a, pm_b = _generic_pass_manager(), _generic_pass_manager()
    engine_a = PrimitiveEngine(StatevectorEstimator(), pass_manager=pm_a)
    engine_b = PrimitiveEngine(StatevectorEstimator(), pass_manager=pm_b)
    engine_a.compile(qc, obs)
    engine_b.compile(qc, obs)
    assert (pm_a.runs, pm_b.runs) == (1, 1)
    # A different observable, extra gate, global phase or angle is a different key.
    engine_a.compile(qc, SparsePauliOp("XII"))
    other = qc.copy()
    other.rx(0.5, 0)
    engine_a.compile(other, obs)
    phased = qc.copy()
    phased.global_phase = 0.25
    engine_a.compile(phased, obs)
    close = qc.copy()
    close.rx(0.5000000001, 0)
    engine_a.compile(close, obs)
    assert pm_a.runs == 5
    engine_a.compile(other, obs)
    engine_a.compile(qc, obs)
    assert pm_a.runs == 5


def test_cache_does_not_follow_a_reused_pass_manager_id():
    import gc

    qc, obs = _shared_circuit()
    pm = _generic_pass_manager()
    PrimitiveEngine(StatevectorEstimator(), pass_manager=pm).compile(qc, obs)
    del pm
    gc.collect()
    newer = _generic_pass_manager()
    PrimitiveEngine(StatevectorEstimator(), pass_manager=newer).compile(qc, obs)
    assert newer.runs == 1


def test_uncacheable_circuits_are_transpiled_every_time():
    from qiskit.circuit.library import UnitaryGate

    w = Parameter("w")
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(np.eye(2)), [0])
    qc.ry(w, 0)
    pm = _generic_pass_manager()
    engine = PrimitiveEngine(StatevectorEstimator(), pass_manager=pm)
    engine.compile(qc, SparsePauliOp("Z"))
    engine.compile(qc, SparsePauliOp("Z"))
    assert pm.runs == 2


def test_cache_is_bounded():
    from qascade.execution import _primitive

    pm = _generic_pass_manager()
    engine = PrimitiveEngine(StatevectorEstimator(), pass_manager=pm)
    w = Parameter("w")
    count = _primitive.TRANSPILE_CACHE_SIZE + 10
    for k in range(count):
        qc = QuantumCircuit(1)
        qc.ry(w, 0)
        qc.rz(0.01 * (k + 1), 0)
        engine.compile(qc, SparsePauliOp("Z"))
    assert pm.runs == count
    assert len(_primitive._TRANSPILE_CACHE) == _primitive.TRANSPILE_CACHE_SIZE


def test_cache_is_thread_safe():
    from concurrent.futures import ThreadPoolExecutor

    qc, obs = _shared_circuit()
    pm = _generic_pass_manager()
    engine = PrimitiveEngine(StatevectorEstimator(), pass_manager=pm)
    with ThreadPoolExecutor(max_workers=8) as pool:
        compiled = list(pool.map(lambda _: engine.compile(qc, obs), range(16)))
    assert pm.runs == 1
    assert all(c.isa_circuit == compiled[0].isa_circuit for c in compiled)
    assert len({id(c.isa_circuit) for c in compiled}) == len(compiled)


def test_failed_transpile_is_not_cached_and_does_not_block():
    qc, obs = _shared_circuit()
    inner = _generic_pass_manager()

    class Flaky:
        runs = 0

        def run(self, circuit):
            Flaky.runs += 1
            if Flaky.runs == 1:
                raise RuntimeError("boom")
            return inner.run(circuit)

    engine = PrimitiveEngine(StatevectorEstimator(), pass_manager=Flaky())
    with pytest.raises(RuntimeError, match="boom"):
        engine.compile(qc, obs)
    engine.compile(qc, obs)
    assert Flaky.runs == 2


def _fixed_fit_data():
    x = np.random.default_rng(0).uniform(-1, 1, size=(20, 3))
    return x, np.sin(x.sum(axis=1))


def test_learner_and_booster_usage_and_pickling_with_pass_manager():
    import pickle

    from qascade import QNNBoostRegressor, QNNRegressor

    x, y = _fixed_fit_data()
    pm = _generic_pass_manager()

    def make():
        return QNNRegressor(
            n_qubits=3,
            max_iter=3,
            random_state=0,
            estimator=StatevectorEstimator(),
            pass_manager=pm,
        )

    learner = make().fit(x, y)
    # Counts recorded before the cache existed.
    assert learner.usage_ == ResourceUsage(100, 60, 2020)
    booster = QNNBoostRegressor(weak_learner=make(), n_estimators=2, random_state=0).fit(x, y)
    assert booster.usage_ == ResourceUsage(240, 120, 4080)
    assert pm.runs == 1  # three fits, one transpilation
    for model in (learner, booster):
        blob = pickle.dumps(model)
        assert b"_TRANSPILE_CACHE" not in blob
        assert b"TranspileCache" not in blob
        loaded = pickle.loads(blob)
        loaded.attach()
        np.testing.assert_allclose(loaded.predict(x[:3]), model.predict(x[:3]), atol=1e-9)


def test_max_batch_size_through_a_learner_engine():
    from qascade import QNNRegressor

    x, y = _fixed_fit_data()
    counter = CountingEstimator(StatevectorEstimator())
    engine = PrimitiveEngine(counter, max_batch_size=16)
    model = QNNRegressor(n_qubits=3, max_iter=2, random_state=0, estimator=engine).fit(x, y)
    sizes = [size for call in counter.calls for size in call["sizes"]]
    assert max(sizes) <= 16
    assert len(sizes) > 2
    assert counter.total_sets == model.usage_.circuit_executions
    reference = QNNRegressor(
        n_qubits=3, max_iter=2, random_state=0, estimator=StatevectorEstimator()
    ).fit(x, y)
    np.testing.assert_allclose(model.predict(x), reference.predict(x), atol=1e-9)
    assert model.usage_ == reference.usage_


# --------------------------------------------------------------------------- several observables


def _multi_circuit(seed=0):
    rng = np.random.default_rng(seed)
    qc = random_circuit(4, 14, rng, num_parameters=3)
    return qc, rng.uniform(-2, 2, size=(5, len(qc.parameters)))


@pytest.mark.parametrize(("kind", "count"), MULTI_CASES)
def test_primitive_sequence_matches_single_compiles(kind, count):
    qc, values = _multi_circuit(count)
    engine = PrimitiveEngine(StatevectorEstimator())
    check_multi_against_singles(
        engine, qc, multi_observables(kind, count, 4), values, 1e-10, 2 if kind == "mixed" else 1
    )


@pytest.mark.parametrize(("kind", "count"), [("z", 3), ("mixed", 2)])
def test_primitive_sequence_matches_statevector_engine(kind, count):
    qc, values = _multi_circuit(7)
    obs = multi_observables(kind, count, 4)
    a = PrimitiveEngine(StatevectorEstimator()).compile(qc, obs)
    b = StatevectorEngine().compile(qc, obs)
    wrt = list(range(a.num_parameters))
    for got, want in zip(
        a.value_and_gradient(values, wrt), b.value_and_gradient(values, wrt), strict=True
    ):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)
    assert a.usage == b.usage


@pytest.mark.aer
@pytest.mark.parametrize(("kind", "count"), [("z", 3), ("mixed", 2)])
def test_aer_sequence_matches_single_compiles(kind, count):
    aer = pytest.importorskip("qiskit_aer.primitives")
    qc, values = _multi_circuit(count)
    engine = PrimitiveEngine(aer.EstimatorV2())
    check_multi_against_singles(
        engine, qc, multi_observables(kind, count, 4), values, 1e-8, 2 if kind == "mixed" else 1
    )


def test_primitive_sequence_pub_layout_and_batching():
    qc, values = _multi_circuit(3)
    counter = CountingEstimator(StatevectorEstimator())
    engine = PrimitiveEngine(counter, max_batch_size=4)
    compiled = engine.compile(qc, multi_observables("z", 3, 4))
    compiled.expectation(np.vstack([values, values]))  # 10 rows
    # Chunks count rows (4, 4, 2); each PUB has shape (rows, K).
    assert [call["sizes"] for call in counter.calls] == [[12], [12], [6]]
    assert compiled.usage.circuit_executions == 10
    assert compiled.usage.expectation_evaluations == 30


def test_primitive_sequence_without_parameters():
    qc = QuantumCircuit(2)
    qc.h(0)
    obs = [SparsePauliOp("IZ"), SparsePauliOp("XI"), SparsePauliOp("IX")]
    compiled = PrimitiveEngine(StatevectorEstimator()).compile(qc, obs)
    np.testing.assert_allclose(compiled.expectation(np.zeros((3, 0))), [[0, 0, 1]] * 3, atol=1e-12)


def test_primitive_sequence_truncated_result_is_reported():
    qc = QuantumCircuit(2)
    qc.h(0)
    engine = PrimitiveEngine(TruncatingEstimator())
    compiled = engine.compile(qc, [SparsePauliOp("IZ"), SparsePauliOp("ZI")])
    with pytest.raises(RuntimeError, match="returned 3 expectation values for a PUB of 2"):
        compiled.expectation(np.zeros((2, 0)))


def test_primitive_sequence_validation_and_row_weights():
    w = Parameter("w")
    qc = QuantumCircuit(2)
    qc.ry(w, 0)
    engine = PrimitiveEngine(StatevectorEstimator())
    with pytest.raises(ValueError, match="empty sequence"):
        engine.compile(qc, [])
    with pytest.raises(ValueError, match="qubits"):
        engine.compile(qc, [SparsePauliOp("IZ"), SparsePauliOp("Z")])
    compiled = engine.compile(qc, [SparsePauliOp("IZ"), SparsePauliOp("ZI")])
    with pytest.raises(ValueError, match="row_weights"):
        compiled.value_and_weighted_gradient(np.zeros((4, 1)), [0], lambda v: np.ones(4))
    assert compiled.expectation(np.zeros((0, 1))).shape == (0, 2)
    value, jac = compiled.value_and_gradient(np.zeros((0, 1)), [0])
    assert value.shape == (0, 2)
    assert jac.shape == (0, 2, 1)


def test_primitive_sequence_usage_and_cost_match_actual():
    qc, values = _multi_circuit(5)
    for kind, bases in (("z", 1), ("mixed", 2)):
        compiled = PrimitiveEngine(StatevectorEstimator()).compile(
            qc, multi_observables(kind, 3, 4)
        )
        wrt = list(range(compiled.num_parameters))
        cost = compiled.execution_cost(5, gradient=True, wrt=wrt)
        compiled.value_and_gradient(values, wrt)
        single = PrimitiveEngine(StatevectorEstimator()).compile(qc, SparsePauliOp("IIIZ"))
        single.value_and_gradient(values, wrt)
        assert compiled.usage.circuit_executions == cost == bases * single.usage.circuit_executions
        assert compiled.usage.expectation_evaluations == 3 * 5
        assert compiled.usage.gradient_evaluations == 3 * 5


def test_transpile_cache_distinguishes_observable_sequences():
    qc, _ = _shared_circuit()
    pm = _generic_pass_manager()
    engine = PrimitiveEngine(StatevectorEstimator(), pass_manager=pm)
    first = [SparsePauliOp("IIZ"), SparsePauliOp("IZI")]
    a = engine.compile(qc, first)
    assert pm.runs == 1
    b = engine.compile(qc, first)
    assert pm.runs == 1  # same sequence: hit
    assert list(b.isa_observable) == list(a.isa_observable)
    others = [
        [SparsePauliOp("IIZ"), SparsePauliOp("ZII")],  # different labels
        [SparsePauliOp("IIZ"), SparsePauliOp("IZI", [0.5])],  # different coefficients
        first[::-1],  # different order
        first[:1],  # a prefix
    ]
    for different in others:
        before = pm.runs
        engine.compile(qc, different)
        assert pm.runs == before + 1
    runs = pm.runs
    engine.compile(qc, SparsePauliOp("IIZ"))  # a single observable equal to the prefix: hit
    assert pm.runs == runs
    assert len(a.isa_observable) == 2


def test_transpile_cache_entries_are_not_shared_for_sequences():
    qc, _ = _shared_circuit()
    pm = _generic_pass_manager()
    engine = PrimitiveEngine(StatevectorEstimator(), pass_manager=pm)
    obs = [SparsePauliOp("IIZ"), SparsePauliOp("IZI")]
    first = engine.compile(qc, obs)
    expected = [o.copy() for o in first.isa_observable]
    first.isa_observable[0].coeffs[0] = 9.0  # mutate a returned observable in place
    second = engine.compile(qc, obs)
    assert pm.runs == 1
    assert list(second.isa_observable) == expected
