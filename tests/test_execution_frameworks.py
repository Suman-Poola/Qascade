"""Tests for CirqEngine and PennyLaneEngine against StatevectorEngine and PrimitiveEngine."""

from __future__ import annotations

import doctest
import pickle

import numpy as np
import pytest
from qiskit.circuit import Parameter, ParameterVector, QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp, random_unitary

qml = pytest.importorskip("pennylane")
cirq = pytest.importorskip("cirq")

from qascade import QNNBoostClassifier, QNNBoostRegressor, QNNRegressor  # noqa: E402
from qascade.circuits import build_qcnn, hardware_efficient_ansatz, zz_feature_map  # noqa: E402
from qascade.exceptions import NotSupportedError  # noqa: E402
from qascade.execution import (  # noqa: E402  # noqa: E402
    CirqEngine,
    PennyLaneEngine,
    PrimitiveEngine,
    StatevectorEngine,
    _cirq,
    _pennylane,
)
from qascade.execution._analysis import analyze_circuit  # noqa: E402
from qascade.execution._flat import flatten_circuit, observable_terms  # noqa: E402
from tests.test_execution_statevector import random_circuit, random_observable  # noqa: E402

ENGINES = {
    "cirq": lambda **kw: CirqEngine(**kw),
    "pennylane": lambda **kw: PennyLaneEngine(qml.device("default.qubit"), **kw),
}


@pytest.fixture(params=sorted(ENGINES))
def make_engine(request):
    return ENGINES[request.param]


def _reuploading_circuit():
    n = 3
    features = ParameterVector("x", n)
    qc = QuantumCircuit(n)
    ansatz = hardware_efficient_ansatz(n, depth=2)
    size = len(ansatz.data) // 3
    for block in range(2):
        for q in range(n):
            qc.ry(features[q], q)
        part = QuantumCircuit(n)
        for inst in ansatz.data[block * size : (block + 1) * size]:
            part.append(
                inst.operation, [part.qubits[ansatz.find_bit(q).index] for q in inst.qubits]
            )
        qc.compose(part, inplace=True)
    weights = sorted(qc.parameters, key=lambda p: p.name)
    weights = [p for p in weights if not p.name.startswith("x")]
    return qc, [*features, *weights]


def _fixed_gate_circuit():
    a, b = Parameter("a"), Parameter("b")
    qc = QuantumCircuit(3)
    for name in ("h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg"):
        getattr(qc, name)(0)
        getattr(qc, name)(2)
        qc.ry(0.3 * a, 1)
        qc.rx(b, 0)
    qc.cx(0, 1)
    qc.cy(1, 2)
    qc.cz(2, 0)
    qc.swap(0, 2)
    qc.rx(0.7, 0)
    qc.ry(a, 1)
    qc.ccx(0, 1, 2)
    qc.rz(-0.4, 2)
    qc.p(1.1, 1)
    qc.p(2 * b + 0.2, 0)
    qc.rxx(0.5, 0, 1)
    qc.ryy(b, 1, 2)
    qc.rzz(-0.9, 0, 2)
    qc.rzx(a, 2, 0)
    qc.rzx(0.8, 1, 2)
    qc.barrier()
    qc.id(0)
    qc.global_phase = 0.7
    return qc, [a, b]


def _zz_circuit():
    fm = zz_feature_map(3, reps=2)
    features = sorted(fm.parameters, key=lambda p: p.name)
    qc = fm.compose(hardware_efficient_ansatz(3, depth=1))
    weights = sorted((p for p in qc.parameters if p not in set(features)), key=lambda p: p.name)
    return qc, [*features, *weights]


def _qcnn_circuit():
    qc, features, weights, _ = build_qcnn(4)
    return qc, [*features, *weights]


CASES = {
    "qcnn": _qcnn_circuit,
    "reuploading": _reuploading_circuit,
    "zz": _zz_circuit,
    "fixed": _fixed_gate_circuit,
}


def _observables(n, rng):
    single = SparsePauliOp("Z" + "I" * (n - 1))
    mixed = SparsePauliOp.from_list(
        [
            ("X" + "I" * (n - 1), 0.4),
            ("I" + "Y" + "I" * (n - 2), -0.3),
            ("Z" * n, 0.5),
            ("I" * n, 0.1),
        ]
    )
    return single, mixed, [single, mixed, random_observable(n, rng)]


def _check(engine, circuit, params, observable, rows):
    ref = StatevectorEngine().compile(circuit, observable, params)
    got = engine.compile(circuit, observable, params)
    wrt = list(range(len(params)))
    np.testing.assert_allclose(got.expectation(rows), ref.expectation(rows), atol=1e-10)
    v_got, g_got = got.value_and_gradient(rows, wrt)
    v_ref, g_ref = ref.value_and_gradient(rows, wrt)
    np.testing.assert_allclose(v_got, v_ref, atol=1e-10)
    np.testing.assert_allclose(g_got, g_ref, atol=1e-10)
    weights = np.random.default_rng(5).normal(size=v_ref.shape)
    subset = wrt[::2]
    vw_got, gw_got = got.value_and_weighted_gradient(rows, subset, lambda _: weights)
    vw_ref, gw_ref = ref.value_and_weighted_gradient(rows, subset, lambda _: weights)
    np.testing.assert_allclose(vw_got, vw_ref, atol=1e-10)
    np.testing.assert_allclose(gw_got, gw_ref, atol=1e-10)


@pytest.mark.parametrize("case", sorted(CASES))
def test_matches_statevector_engine(make_engine, case):
    circuit, params = CASES[case]()
    rng = np.random.default_rng(1)
    rows = rng.uniform(-3, 3, size=(5, len(params)))
    for observable in _observables(circuit.num_qubits, rng):
        _check(make_engine(), circuit, params, observable, rows)


def test_circuit_without_parameters(make_engine):
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    obs = [SparsePauliOp("ZZ"), SparsePauliOp("XX"), SparsePauliOp("ZI")]
    out = make_engine().compile(qc, obs, []).expectation(np.zeros((3, 0)))
    np.testing.assert_allclose(out, np.tile([1.0, 1.0, 0.0], (3, 1)), atol=1e-12)
    out = make_engine().compile(qc, SparsePauliOp("XX"), []).expectation(np.zeros((2, 0)))
    np.testing.assert_allclose(out, [1.0, 1.0], atol=1e-12)


def test_endianness_asymmetric_observable(make_engine):
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.ry(0.4, 2)
    zero = np.zeros((1, 0))
    for label in ("ZII", "IIZ", "IZI", "XII", "IIX"):
        ref = StatevectorEngine().compile(qc, SparsePauliOp(label), []).expectation(zero)
        got = make_engine().compile(qc, SparsePauliOp(label), []).expectation(zero)
        np.testing.assert_allclose(got, ref, atol=1e-12)


def test_random_circuits_against_statevector(make_engine):
    for seed in range(4):
        rng = np.random.default_rng(seed)
        circuit = random_circuit(4, 16, rng, num_parameters=3)
        params = sorted(circuit.parameters, key=lambda p: p.name)
        rows = rng.normal(size=(4, len(params)))
        _check(make_engine(), circuit, params, random_observable(4, rng), rows)


def test_usage_and_execution_cost_equal_primitive_engine(make_engine):
    circuit, params = _fixed_gate_circuit()
    rows = np.random.default_rng(2).normal(size=(4, len(params)))
    _, mixed, many = _observables(3, np.random.default_rng(2))
    for observable in (mixed, many):
        reference = PrimitiveEngine(StatevectorEstimator()).compile(circuit, observable, params)
        got = make_engine().compile(circuit, observable, params)
        assert got.n_outputs == reference.n_outputs
        assert got.n_bases == reference.n_bases
        for compiled in (reference, got):
            compiled.expectation(rows)
            compiled.value_and_gradient(rows, [0, 1])
            compiled.value_and_weighted_gradient(rows, [1], np.ones_like)
        assert got.usage == reference.usage
        for kwargs in ({}, {"gradient": True}, {"gradient": True, "wrt": [1]}):
            assert got.execution_cost(7, **kwargs) == reference.execution_cost(7, **kwargs)


def test_max_batch_size_chunking_is_identical(make_engine):
    circuit, params = _qcnn_circuit()
    rows = np.random.default_rng(3).uniform(-2, 2, size=(7, len(params)))
    obs = [SparsePauliOp("ZIII"), SparsePauliOp("IXII")]
    whole = make_engine().compile(circuit, obs, params)
    chunked = make_engine(max_batch_size=3).compile(circuit, obs, params)
    np.testing.assert_allclose(whole.expectation(rows), chunked.expectation(rows), atol=1e-13)
    v1, g1 = whole.value_and_gradient(rows, [0, 5, 6])
    v2, g2 = chunked.value_and_gradient(rows, [0, 5, 6])
    np.testing.assert_allclose(v1, v2, atol=1e-13)
    np.testing.assert_allclose(g1, g2, atol=1e-13)
    with pytest.raises(ValueError, match="positive"):
        make_engine(max_batch_size=0)


def test_unsupported_gate_raises_naming_it(make_engine):
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.iswap(0, 1)
    with pytest.raises(NotSupportedError, match="iswap"):
        make_engine().compile(qc, SparsePauliOp("ZZ"))
    qc = QuantumCircuit(1)
    qc.u(Parameter("t"), 0.1, 0.2, 0)
    with pytest.raises(NotSupportedError, match="'u'"):
        make_engine().compile(qc, SparsePauliOp("Z"))
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with pytest.raises(NotSupportedError, match="measure"):
        make_engine().compile(qc, SparsePauliOp("Z"))
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(random_unitary(4, seed=0)), [0, 1])
    with pytest.raises(NotSupportedError, match="unitary"):
        make_engine().compile(qc, SparsePauliOp("ZZ"))


def test_flat_circuit_format():
    a = Parameter("a")
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.p(a, 1)
    qc.rzx(0.5, 1, 0)
    qc.barrier()
    qc.ry(2 * a, 0)
    flat = flatten_circuit(analyze_circuit(qc))
    assert flat.num_qubits == 2
    assert flat.num_parameters == 2
    assert [(o.name, o.qubits, o.parameter, o.angle) for o in flat.operations] == [
        ("h", (0,), None, None),
        ("rz", (1,), 0, None),
        ("rzx", (1, 0), None, 0.5),
        ("ry", (0,), 1, None),
    ]
    terms = observable_terms(SparsePauliOp.from_list([("XIZ", 0.5), ("III", -1.0)]))
    assert terms == [(0.5, ((0, "Z"), (2, "X"))), (-1.0, ())]


def test_constructor_type_checks_and_repr():
    with pytest.raises(TypeError, match="SimulatesExpectationValues"):
        CirqEngine(object())
    with pytest.raises(TypeError, match="PennyLane device"):
        PennyLaneEngine(object())
    assert "Simulator" in repr(CirqEngine(max_batch_size=4))
    assert "default.qubit" in repr(PennyLaneEngine(qml.device("default.qubit")))


def test_exactness():
    assert CirqEngine().exact
    assert CirqEngine(cirq.Simulator(noise=cirq.depolarize(0.01))).exact is False
    assert PennyLaneEngine(qml.device("default.qubit")).exact


def test_pennylane_with_shots_is_not_exact_and_estimates():
    with pytest.warns(
        Warning, match="shots"
    ):  # shots on a device are deprecated in recent PennyLane
        device = qml.device("default.qubit", shots=20000, seed=0)
    engine = PennyLaneEngine(device)
    assert engine.exact is False
    qc = QuantumCircuit(1)
    qc.ry(Parameter("t"), 0)
    value = engine.compile(qc, SparsePauliOp("Z")).expectation(np.array([[1.0], [2.0]]))
    np.testing.assert_allclose(value, np.cos([1.0, 2.0]), atol=0.05)
    assert not np.allclose(value, np.cos([1.0, 2.0]), atol=1e-6)


def test_pennylane_lightning_if_installed():
    pytest.importorskip("pennylane_lightning")
    circuit, params = _fixed_gate_circuit()
    rows = np.random.default_rng(0).normal(size=(3, 2))
    engine = PennyLaneEngine(qml.device("lightning.qubit", wires=3))
    _check(engine, circuit, params, SparsePauliOp.from_list([("XZI", 0.3), ("IIY", 0.2)]), rows)


def test_pennylane_device_too_small_and_named_wires():
    qc = QuantumCircuit(3)
    qc.h(2)
    with pytest.raises(ValueError, match="only 2 wires"):
        PennyLaneEngine(qml.device("default.qubit", wires=2)).compile(qc, SparsePauliOp("ZII"))
    named = PennyLaneEngine(qml.device("default.qubit", wires=["a", "b", "c", "d"]))
    out = named.compile(qc, SparsePauliOp("ZII"), []).expectation(np.zeros((1, 0)))
    np.testing.assert_allclose(out, [0.0], atol=1e-12)


def test_missing_framework_gives_install_hint(monkeypatch):
    import sys

    for name in ("cirq", "pennylane"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=r"qascade\[cirq\]"):
        CirqEngine()
    with pytest.raises(ImportError, match=r"qascade\[pennylane\]"):
        PennyLaneEngine(object())


def test_doctests():
    for module in (_cirq, _pennylane):
        result = doctest.testmod(module, optionflags=doctest.ELLIPSIS)
        assert result.failed == 0
        assert result.attempted > 0


# --------------------------------------------------------------------------- learners


def _data():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(24, 3))
    return x, np.sin(x.sum(axis=1)), (x[:, 0] + x[:, 1] > 0).astype(int)


def test_qnn_regressor_fit_matches_statevector_and_pickles(make_engine):
    x, y, _ = _data()
    reference = QNNRegressor(n_qubits=3, max_iter=4, random_state=0).fit(x, y)
    model = QNNRegressor(n_qubits=3, max_iter=4, random_state=0, estimator=make_engine()).fit(x, y)
    np.testing.assert_allclose(model.predict(x), reference.predict(x), atol=1e-8)
    np.testing.assert_allclose(model.weights_, reference.weights_, atol=1e-8)
    assert model.usage_ == reference.usage_
    loaded = pickle.loads(pickle.dumps(model))
    loaded.attach(estimator=make_engine())
    np.testing.assert_allclose(loaded.predict(x), reference.predict(x), atol=1e-8)


def test_boosters_match_statevector(make_engine):
    x, y, labels = _data()

    def learner(engine):
        return QNNRegressor(n_qubits=3, max_iter=3, random_state=0, estimator=engine)

    ref = QNNBoostRegressor(weak_learner=learner(None), n_estimators=2, random_state=0).fit(x, y)
    got = QNNBoostRegressor(
        weak_learner=learner(make_engine()), n_estimators=2, random_state=0
    ).fit(x, y)
    np.testing.assert_allclose(got.predict(x), ref.predict(x), atol=1e-8)
    assert got.usage_ == ref.usage_
    loaded = pickle.loads(pickle.dumps(got))
    loaded.attach(estimator=make_engine())
    np.testing.assert_allclose(loaded.predict(x), ref.predict(x), atol=1e-8)

    ref_c = QNNBoostClassifier(weak_learner=learner(None), n_estimators=2, random_state=0)
    got_c = QNNBoostClassifier(weak_learner=learner(make_engine()), n_estimators=2, random_state=0)
    ref_c.fit(x, labels)
    got_c.fit(x, labels)
    np.testing.assert_allclose(got_c.decision_function(x), ref_c.decision_function(x), atol=1e-8)
