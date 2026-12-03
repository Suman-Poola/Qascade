"""OpenQASM 3 export of a fitted circuit learner (``to_qasm3``) and its inputs and observable."""

from __future__ import annotations

import pickle
import re
from typing import Any

import numpy as np
import pytest
from qiskit import qasm3
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.quantum_info import Statevector
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError

from qascade import QNNBoostClassifier
from qascade.learners import CircuitRegressor, QNNRegressor


def qasm_name(name: str) -> str:
    """The name qiskit's qasm3 exporter gives a parameter (see ``to_qasm3``)."""
    if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
        return name
    return "_" + re.sub(r"[^A-Za-z_0-9]", "_", name)


def expectations_from_program(model: Any, X: np.ndarray) -> np.ndarray:
    """Expectation values of the exported program, for each row of ``X``, as ``(n, K)``."""
    program = model.to_qasm3()
    loaded = qasm3.loads(program)
    by_name = {p.name: p for p in loaded.parameters}
    n_features = model._n_feature_parameters
    names = [qasm_name(p.name) for p in model._parameters[:n_features]]
    assert set(names) == set(by_name), "the program declares the feature inputs"
    values = model.feature_parameter_values(X)
    observables = model.observable_
    if not isinstance(observables, tuple):
        observables = (observables,)
    out = np.empty((X.shape[0], len(observables)))
    for row in range(X.shape[0]):
        binding = {by_name[name]: float(values[row, j]) for j, name in enumerate(names)}
        state = Statevector(loaded.assign_parameters(binding))
        for k, observable in enumerate(observables):
            out[row, k] = state.expectation_value(observable).real
    return out


def check_program_matches_learner(model: Any, X: np.ndarray) -> None:
    expected = model._outputs(model.feature_parameter_values(X))
    expected = expected.reshape(X.shape[0], -1)
    np.testing.assert_allclose(expectations_from_program(model, X), expected, atol=1e-10)


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.uniform(-1.0, 2.0, size=(16, 3))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] * X[:, 2]
    return X, y


def custom_circuit() -> CircuitRegressor:
    a, b = Parameter("a"), Parameter("b")
    w0, w1, w2 = Parameter("w0"), Parameter("w1"), Parameter("w2")
    circuit = QuantumCircuit(2)
    circuit.ry(a, 0)
    circuit.rx(b, 1)
    circuit.cx(0, 1)
    circuit.rz(w0, 0)
    circuit.ry(w1, 1)
    circuit.rx(w2, 0)
    return CircuitRegressor(circuit, [a, b], [w0, w1, w2], max_iter=3, random_state=0)


def test_qcnn_default_matches_learner(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    model = QNNRegressor(n_qubits=4, max_iter=2, random_state=0).fit(X[:, :2], y)
    check_program_matches_learner(model, X[:4, :2])


def test_hardware_efficient_reuploading_matches_learner(
    data: tuple[np.ndarray, np.ndarray],
) -> None:
    X, y = data
    model = QNNRegressor(
        n_qubits=4, ansatz="hardware_efficient", reuploading=2, max_iter=2, random_state=0
    ).fit(X[:, :2], y)
    check_program_matches_learner(model, X[:4, :2])


def test_zz_feature_map_uses_derived_angles(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    model = QNNRegressor(
        n_qubits=4,
        feature_map="zz",
        ansatz="hardware_efficient",
        reuploading=2,
        max_iter=2,
        random_state=0,
    ).fit(X, y)
    # Three features give three angles and three pairwise products: six feature parameters.
    assert model.feature_parameter_values(X[:4]).shape == (4, 6)
    check_program_matches_learner(model, X[:4])


def test_custom_circuit_matches_learner(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    model = custom_circuit().fit(X[:, :2], y)
    check_program_matches_learner(model, X[:4, :2])


def test_program_declares_feature_inputs_and_no_weights(
    data: tuple[np.ndarray, np.ndarray],
) -> None:
    X, y = data
    model = QNNRegressor(n_qubits=4, max_iter=2, random_state=0).fit(X[:, :2], y)
    program = model.to_qasm3()
    assert program.startswith("OPENQASM 3.0;")
    assert re.findall(r"input float\[64\] (\w+);", program) == ["_x_0_", "_x_1_"]
    assert "w[" not in program


def test_feature_parameter_values_are_scaled_inputs(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, _ = data
    model = QNNRegressor(n_qubits=4, max_iter=2, random_state=0).fit(X[:, :2], X[:, 0])
    X2 = X[:, :2]
    values = model.feature_parameter_values(X2)
    assert values.shape == (X2.shape[0], 2)
    assert np.min(values) >= -1e-12
    assert np.max(values) <= np.pi + 1e-12
    # Fit-time minmax scaling sends the training minimum to 0 and maximum to pi.
    np.testing.assert_allclose(values.min(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(values.max(axis=0), np.pi)


def test_unfitted_raises() -> None:
    model = QNNRegressor(n_qubits=4)
    with pytest.raises(NotFittedError):
        model.to_qasm3()
    with pytest.raises(NotFittedError):
        model.feature_parameter_values(np.zeros((2, 1)))
    with pytest.raises(NotFittedError):
        _ = model.observable_


def test_pickle_round_trip_exports_same_program(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    model = QNNRegressor(n_qubits=4, max_iter=2, random_state=0).fit(X[:, :2], y)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.to_qasm3() == model.to_qasm3()
    np.testing.assert_allclose(
        restored.feature_parameter_values(X[:4, :2]),
        model.feature_parameter_values(X[:4, :2]),
    )


def test_observable_is_single_for_single_output(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    model = QNNRegressor(n_qubits=4, max_iter=2, random_state=0).fit(X[:, :2], y)
    assert not isinstance(model.observable_, tuple)


def test_shared_multiclass_program_loads() -> None:
    X, y = load_iris(return_X_y=True)
    model: Any = QNNBoostClassifier(
        multiclass="shared",
        weak_learner=QNNRegressor(n_qubits=4, ansatz="hardware_efficient", max_iter=2),
        n_estimators=1,
        random_state=0,
    ).fit(X, y)
    learner: Any = model.estimators_[0][0]
    loaded = qasm3.loads(learner.to_qasm3())
    assert loaded.num_qubits == 4
    observables = learner.observable_
    assert isinstance(observables, tuple)
    assert len(observables) == 3
    # The stage's learner sees only its feature subset.
    features = model.estimator_features_[0][0]
    check_program_matches_learner(learner, X[:3][:, features])
