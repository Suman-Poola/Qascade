"""Tests for qascade.interop: circuits written in Cirq or PennyLane."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from qiskit.circuit import ParameterVector, QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from sklearn.base import clone

from qascade import CircuitRegressor
from qascade.exceptions import NotSupportedError
from qascade.execution import StatevectorEngine
from qascade.interop import (
    from_cirq,
    from_pennylane,
    observable_from_cirq,
    observable_from_pennylane,
)

PAULIS = ("X", "Y", "Z")


def qiskit_expectations(qc, parameters, values, observables):
    compiled = StatevectorEngine().compile(qc, observables, parameters)
    return compiled.expectation(np.asarray([values], dtype=float))[0]


def finite_difference(qc, parameters, values, observable, eps=1e-6):
    grad = []
    for i in range(len(values)):
        plus, minus = np.array(values, float), np.array(values, float)
        plus[i] += eps
        minus[i] -= eps
        up = qiskit_expectations(qc, parameters, plus, [observable])[0]
        down = qiskit_expectations(qc, parameters, minus, [observable])[0]
        grad.append((up - down) / (2 * eps))
    return np.array(grad)


def check_gradient(qc, parameters, values, observable):
    compiled = StatevectorEngine().compile(qc, observable, parameters)
    _, grad = compiled.value_and_gradient(
        np.asarray([values], float), wrt=list(range(len(parameters)))
    )
    np.testing.assert_allclose(
        grad[0], finite_difference(qc, parameters, values, observable), atol=1e-6
    )


def random_pauli_labels(n, rng, count=5):
    labels = ["".join(rng.choice(["I", *PAULIS], size=n)) for _ in range(count)]
    return [lab if set(lab) != {"I"} else "Z" + lab[1:] for lab in labels]


# ------------------------------------------------------------------------------------ Cirq


@pytest.fixture
def cirq():
    return pytest.importorskip("cirq")


@pytest.fixture
def sympy(cirq):
    return pytest.importorskip("sympy")


def cirq_circuit(cirq, sympy):
    q = cirq.LineQubit.range(3)
    x0, x1, w0, w1, w2 = sympy.symbols("x0 x1 w0 w1 w2")
    ops = [
        cirq.rx(x0).on(q[0]),
        cirq.ry(2 * x1 + 0.3).on(q[1]),
        cirq.H(q[2]),
        cirq.CNOT(q[0], q[1]),
        cirq.rz(w0).on(q[1]),
        cirq.XPowGate(exponent=w1 / sympy.pi, global_shift=-0.5).on(q[2]),
        cirq.YPowGate(exponent=0.3).on(q[0]),
        cirq.ZPowGate(exponent=0.25).on(q[1]),
        cirq.XX(q[0], q[2]) ** (w2 / sympy.pi),
        cirq.YYPowGate(exponent=-w0 / sympy.pi + 0.1).on(q[1], q[2]),
        cirq.ZZPowGate(exponent=x0 / sympy.pi).on(q[0], q[1]),
        cirq.CZ(q[2], q[0]) ** (w1 / sympy.pi),
        cirq.CNOT(q[1], q[2]) ** (0.5 * x1 / sympy.pi + 0.2),
        cirq.CZ(q[0], q[1]),
        cirq.SWAP(q[0], q[2]),
        cirq.S(q[1]),
        cirq.T(q[0]),
        cirq.X(q[2]),
        cirq.Y(q[1]),
        cirq.Z(q[0]),
        cirq.CCX(q[0], q[1], q[2]),
        cirq.MatrixGate(cirq.unitary(cirq.rx(0.7)) @ cirq.unitary(cirq.H)).on(q[2]),
        cirq.MatrixGate(cirq.unitary(cirq.CNOT**0.3)).on(q[2], q[0]),
    ]
    return cirq.Circuit(ops), q, [x0, x1], [w0, w1, w2]


def test_from_cirq_matches_cirq_simulation(cirq, sympy):
    circuit, q, feats, wts = cirq_circuit(cirq, sympy)
    qc, fp, wp = from_cirq(circuit, feats, wts)
    rng = np.random.default_rng(0)
    values = rng.uniform(-2, 2, size=5)
    resolver = dict(zip([*feats, *wts], values, strict=True))
    state = (
        cirq.Simulator(dtype=np.complex128)
        .simulate(cirq.resolve_parameters(circuit, resolver), qubit_order=q)
        .final_state_vector
    )
    observables = []
    expected = []
    for label in random_pauli_labels(3, rng, 8):
        # Cirq side: qubit i carries label[i]; the Qiskit label is little-endian.
        string = cirq.PauliString(
            {q[i]: getattr(cirq, c) for i, c in enumerate(label) if c != "I"}, 0.7
        )
        pauli_sum = cirq.PauliSum.from_pauli_strings([string])
        observables.append(observable_from_cirq(pauli_sum, q))
        expected.append(
            pauli_sum.expectation_from_state_vector(state, {qq: i for i, qq in enumerate(q)}).real
        )
    got = qiskit_expectations(qc, [*fp, *wp], values, observables)
    np.testing.assert_allclose(got, expected, atol=1e-10)


def test_from_cirq_gradient(cirq, sympy):
    circuit, q, feats, wts = cirq_circuit(cirq, sympy)
    qc, fp, wp = from_cirq(circuit, feats, wts)
    obs = observable_from_cirq(cirq.Z(q[0]) * cirq.X(q[1]) + 0.5 * cirq.Y(q[2]), q)
    check_gradient(qc, [*fp, *wp], np.random.default_rng(1).uniform(-2, 2, 5), obs)


def test_from_cirq_qubit_order_and_nonline_qubits(cirq, sympy):
    a, b = cirq.NamedQubit("a"), cirq.NamedQubit("b")
    s = sympy.Symbol("s")
    circuit = cirq.Circuit(cirq.rx(s).on(b), cirq.CNOT(b, a))
    qc, fp, _ = from_cirq(circuit, [s], [], qubits=[b, a])
    obs = observable_from_cirq(cirq.Z(a), [b, a])
    assert obs == SparsePauliOp("ZI")
    value = qiskit_expectations(qc, fp, [0.8], [obs])[0]
    assert value == pytest.approx(np.cos(0.8))
    qc2, _, _ = from_cirq(circuit, [s], [])
    assert qc2.num_qubits == 2
    with pytest.raises(ValueError, match="not in qubits"):
        from_cirq(circuit, [s], [], qubits=[a])


def test_observable_from_cirq_round_trip_with_engine(cirq):
    from qascade.execution._cirq import _to_cirq_observable

    q = cirq.LineQubit.range(3)
    original = SparsePauliOp.from_list([("XIZ", 0.4), ("IYY", -1.2), ("III", 0.3)])
    back = observable_from_cirq(_to_cirq_observable(cirq, original, q), q)
    assert back.simplify() == original.simplify()
    with pytest.raises(ValueError, match="complex"):
        observable_from_cirq(1j * cirq.Z(q[0]), q)
    with pytest.raises(ValueError, match="not in qubits"):
        observable_from_cirq(cirq.Z(cirq.LineQubit(9)), q)


def test_from_cirq_errors(cirq, sympy):
    a = cirq.LineQubit(0)
    s, t = sympy.symbols("s t")
    with pytest.raises(NotSupportedError, match="measurement"):
        from_cirq(cirq.Circuit(cirq.rx(s).on(a), cirq.measure(a)), [s], [])
    with pytest.raises(NotSupportedError, match="not affine"):
        from_cirq(cirq.Circuit(cirq.rx(s**2).on(a)), [s], [])
    with pytest.raises(NotSupportedError, match="several symbols"):
        from_cirq(cirq.Circuit(cirq.rx(s * t).on(a)), [s], [t])
    with pytest.raises(NotSupportedError, match="parameterised"):
        from_cirq(cirq.Circuit((cirq.H**s).on(a)), [s], [])
    with pytest.raises(NotSupportedError, match="not affine"):
        from_cirq(cirq.Circuit(cirq.rx(sympy.sin(s)).on(a)), [s], [])
    with pytest.raises(ValueError, match="neither feature nor weight"):
        from_cirq(cirq.Circuit(cirq.rx(t).on(a)), [s], [])
    with pytest.raises(ValueError, match="distinct"):
        from_cirq(cirq.Circuit(cirq.rx(s).on(a)), [s], [s])
    with pytest.raises(TypeError, match=r"sympy\.Symbol"):
        from_cirq(cirq.Circuit(cirq.rx(s).on(a)), ["s"], [])


def test_regressor_on_cirq_circuit_equals_qiskit(cirq, sympy):
    a, b = cirq.LineQubit.range(2)
    x, w0, w1 = sympy.symbols("x w0 w1")
    circuit = cirq.Circuit(cirq.ry(x).on(a), cirq.CNOT(a, b), cirq.rx(w0).on(a), cirq.rz(w1).on(b))
    qc, fp, wp = from_cirq(circuit, [x], [w0, w1])
    obs = observable_from_cirq(cirq.Z(a) + cirq.Z(b), [a, b])

    xs, ws = ParameterVector("x", 1), ParameterVector("w", 2)
    ref = QuantumCircuit(2)
    ref.ry(xs[0], 0)
    ref.cx(0, 1)
    ref.rx(ws[0], 0)
    ref.rz(ws[1], 1)
    ref_obs = SparsePauliOp.from_list([("IZ", 1.0), ("ZI", 1.0)])

    X = np.linspace(-1, 1, 25).reshape(-1, 1)
    y = np.sin(2 * X[:, 0])
    kw = {"max_iter": 8, "random_state": 3}
    model = CircuitRegressor(qc, fp, wp, obs, **kw).fit(X, y)
    ref_model = CircuitRegressor(ref, xs, ws, ref_obs, **kw).fit(X, y)
    np.testing.assert_allclose(model.weights_, ref_model.weights_, atol=1e-10)
    np.testing.assert_allclose(model.predict(X), ref_model.predict(X), atol=1e-10)

    cloned = clone(model)
    assert cloned.get_params()["circuit"] == qc
    assert cloned.get_params()["feature_parameters"] == fp
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict(X), model.predict(X), atol=1e-12)


# -------------------------------------------------------------------------------- PennyLane


@pytest.fixture
def qml():
    return pytest.importorskip("pennylane")


WIRES = [0, "b", 2]


def pl_qfunc(qml):
    unitary = np.linalg.qr(np.arange(1.0, 17.0).reshape(4, 4) ** 1.3)[0]

    def qfunc(x, w):
        qml.RX(x[0], wires=0)
        qml.RY(2 * x[1] + 0.3, wires="b")
        qml.Hadamard(wires=2)
        qml.CNOT(wires=[0, "b"])
        qml.RZ(w[0], wires="b")
        qml.PhaseShift(-w[1], wires=2)
        qml.IsingXX(w[2], wires=[0, 2])
        qml.IsingYY(0.4 - w[0], wires=["b", 2])
        qml.IsingZZ(x[0], wires=[0, "b"])
        qml.CRX(w[1], wires=[2, 0])
        qml.CRY(0.5 * x[1], wires=[0, 2])
        qml.CRZ(w[2], wires=["b", 0])
        qml.Rot(w[0], x[1], 0.2, wires=2)
        qml.CZ(wires=[2, 0])
        qml.SWAP(wires=[0, 2])
        qml.S(wires="b")
        qml.T(wires=0)
        qml.PauliX(wires=2)
        qml.PauliY(wires="b")
        qml.PauliZ(wires=0)
        qml.Toffoli(wires=[0, "b", 2])
        qml.SX(wires=0)
        qml.Identity(wires=0)
        qml.QubitUnitary(unitary, wires=[2, 0])

    return qfunc


def pl_reference(qml, qfunc, x, w, observables):
    dev = qml.device("default.qubit", wires=WIRES)

    @qml.qnode(dev)
    def circuit():
        qfunc(x, w)
        return [qml.expval(o) for o in observables]

    return np.array(circuit(), dtype=float)


def pl_observables(qml, rng):
    out = []
    for label in random_pauli_labels(3, rng, 8):
        factors = [getattr(qml, "Pauli" + c)(WIRES[i]) for i, c in enumerate(label) if c != "I"]
        out.append(0.7 * qml.prod(*factors) if len(factors) > 1 else 0.7 * factors[0])
    return out


def test_from_pennylane_matches_pennylane_simulation(qml):
    qfunc = pl_qfunc(qml)
    qc, fp, wp = from_pennylane(qfunc, WIRES, 2, 3)
    rng = np.random.default_rng(2)
    x, w = rng.uniform(-2, 2, 2), rng.uniform(-2, 2, 3)
    observables = pl_observables(qml, rng)
    expected = pl_reference(qml, qfunc, x, w, observables)
    converted = [observable_from_pennylane(o, WIRES) for o in observables]
    got = qiskit_expectations(qc, [*fp, *wp], [*x, *w], converted)
    np.testing.assert_allclose(got, expected, atol=1e-10)


def test_from_pennylane_gradient(qml):
    qc, fp, wp = from_pennylane(pl_qfunc(qml), WIRES, 2, 3)
    obs = observable_from_pennylane(qml.PauliZ(0) @ qml.PauliX("b") + 0.5 * qml.PauliY(2), WIRES)
    check_gradient(qc, [*fp, *wp], np.random.default_rng(4).uniform(-2, 2, 5), obs)


def test_from_pennylane_templates(qml):
    n = 3

    def qfunc(x, w):
        qml.AngleEmbedding(x, wires=range(n))
        qml.StronglyEntanglingLayers(w[:18].reshape(2, 3, 3), wires=range(n))
        qml.BasicEntanglerLayers(w[18:].reshape(2, 3), wires=range(n))

    qc, fp, wp = from_pennylane(qfunc, n, 3, 24)
    rng = np.random.default_rng(5)
    x, w = rng.uniform(-2, 2, 3), rng.uniform(-2, 2, 24)
    obs = [qml.PauliZ(0), qml.PauliZ(1) @ qml.PauliX(2)]
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def reference():
        qfunc(x, w)
        return [qml.expval(o) for o in obs]

    converted = [observable_from_pennylane(o, n) for o in obs]
    got = qiskit_expectations(qc, [*fp, *wp], [*x, *w], converted)
    np.testing.assert_allclose(got, np.array(reference(), float), atol=1e-10)
    check_gradient(qc, [*fp, *wp], [*x, *w], converted[1])


def test_from_pennylane_shapes_tape_and_qnode(qml):
    def qfunc(x, w):
        qml.RX(x[1, 0], wires=0)
        qml.RY(w[0], wires=0)

    qc, fp, wp = from_pennylane(qfunc, 1, (2, 1), 1, feature_name="f", weight_name="t")
    assert [p.name for p in fp] == ["f[0]", "f[1]"]
    assert [p.name for p in wp] == ["t[0]"]
    assert qc.num_qubits == 1

    node = qml.QNode(qfunc, qml.device("default.qubit", wires=1))
    qc2, _, _ = from_pennylane(node, 1, (2, 1), 1)
    assert qc2.num_parameters == 2

    tape = qml.tape.QuantumScript([qml.RX(0.3, 0), qml.Hadamard(0)])
    qc3, f3, w3 = from_pennylane(tape, 1, 0, 0)
    assert qc3.num_parameters == 0
    assert f3 == ()
    assert w3 == ()
    with pytest.raises(ValueError, match="no inputs"):
        from_pennylane(tape, 1, 1, 0)


def test_observable_from_pennylane(qml):
    from qascade.execution._pennylane import _to_pennylane_observable

    original = SparsePauliOp.from_list([("XIZ", 0.4), ("IYY", -1.2)])
    wires = list(range(3))
    back = observable_from_pennylane(_to_pennylane_observable(qml, original, wires), wires)
    assert back.simplify() == original.simplify()
    h = qml.Hamiltonian([1.0, 0.5], [qml.PauliZ(0), qml.PauliX(1)])
    assert observable_from_pennylane(h, 2) == SparsePauliOp.from_list([("IZ", 1.0), ("XI", 0.5)])
    with pytest.raises(ValueError, match="not in wires"):
        observable_from_pennylane(qml.PauliZ(5), 2)
    with pytest.raises(ValueError, match="Pauli"):
        observable_from_pennylane(qml.Hermitian(np.eye(2), wires=0), 1)


def test_from_pennylane_errors(qml):
    def product(x, w):
        qml.RX(x[0] * w[0], wires=0)

    with pytest.raises(NotSupportedError, match="not affine"):
        from_pennylane(product, 1, 1, 1)

    def two(x, w):
        qml.RX(x[0] + w[0], wires=0)

    with pytest.raises(NotSupportedError, match="several"):
        from_pennylane(two, 1, 1, 1)

    def nonlinear(x, w):
        qml.RX(np.sin(x[0]), wires=0)

    with pytest.raises(NotSupportedError, match="not affine"):
        from_pennylane(nonlinear, 1, 1, 0)

    threshold = np.random.default_rng(20240607).uniform(0.2, 0.9, size=1)[0] + 0.05

    def branching(x, w):
        if x[0] > threshold:
            qml.PauliX(wires=0)

    with pytest.raises(NotSupportedError, match="structure"):
        from_pennylane(branching, 1, 1, 0)

    def unsupported(x, w):
        qml.RX(x[0], wires=0)
        qml.Hermitian(np.array([[x[0], 0], [0, 1.0]]), wires=0)

    with pytest.raises(NotSupportedError):
        from_pennylane(unsupported, 1, 1, 0)

    def wrong_wire(x, w):
        qml.RX(x[0], wires=3)

    with pytest.raises(ValueError, match="wire"):
        from_pennylane(wrong_wire, 2, 1, 0)

    with pytest.raises(ValueError, match="differ"):
        from_pennylane(wrong_wire, 4, 1, 0, feature_name="x", weight_name="x")


def test_regressor_on_pennylane_circuit_equals_qiskit(qml):
    def qfunc(x, w):
        qml.RY(x[0], wires=0)
        qml.CNOT(wires=[0, 1])
        qml.RX(w[0], wires=0)
        qml.RZ(w[1], wires=1)

    qc, fp, wp = from_pennylane(qfunc, 2, 1, 2)
    obs = observable_from_pennylane(qml.PauliZ(0) + qml.PauliZ(1), 2)
    ref = QuantumCircuit(2)
    ref.ry(fp[0], 0)
    ref.cx(0, 1)
    ref.rx(wp[0], 0)
    ref.rz(wp[1], 1)
    ref_obs = SparsePauliOp.from_list([("IZ", 1.0), ("ZI", 1.0)])
    X = np.linspace(-1, 1, 25).reshape(-1, 1)
    y = np.sin(2 * X[:, 0])
    kw = {"max_iter": 8, "random_state": 3}
    model = CircuitRegressor(qc, fp, wp, obs, **kw).fit(X, y)
    ref_model = CircuitRegressor(ref, fp, wp, ref_obs, **kw).fit(X, y)
    np.testing.assert_allclose(model.weights_, ref_model.weights_, atol=1e-10)
    np.testing.assert_allclose(model.predict(X), ref_model.predict(X), atol=1e-10)
    assert clone(model).get_params()["weight_parameters"] == wp
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict(X), model.predict(X), atol=1e-12)


def test_converted_circuit_runs_on_the_other_engines(qml, cirq):
    from qascade.execution import CirqEngine, PennyLaneEngine

    def qfunc(x, w):
        qml.RX(x[0], wires=0)
        qml.CNOT(wires=[0, 1])
        qml.RY(w[0], wires=1)

    qc, fp, wp = from_pennylane(qfunc, 2, 1, 1)
    obs = SparsePauliOp("ZZ")
    values = np.array([[0.4, 1.1]])
    reference = StatevectorEngine().compile(qc, obs, [*fp, *wp]).expectation(values)
    for engine in (CirqEngine(), PennyLaneEngine(qml.device("default.qubit"))):
        got = engine.compile(qc, obs, [*fp, *wp]).expectation(values)
        np.testing.assert_allclose(got, reference, atol=1e-10)
