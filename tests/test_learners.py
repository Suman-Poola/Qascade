"""Tests for qascade.learners."""

from __future__ import annotations

import copy
import doctest
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest
from qiskit.circuit import Parameter, ParameterVector, QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager
from sklearn import config_context
from sklearn.base import clone
from sklearn.datasets import make_moons
from sklearn.utils._param_validation import InvalidParameterError
from sklearn.utils.estimator_checks import parametrize_with_checks

from qascade import learners
from qascade.circuits import angle_feature_map, build_qcnn, qcnn_ansatz
from qascade.exceptions import NotSupportedError, QascadeError
from qascade.execution import StatevectorEngine, _statevector
from qascade.learners import CircuitRegressor, QNNRegressor, _WeightedMSE
from qascade.optimizers import SPSA, Adam


class ReuploadingMap:
    """Angle map that accepts any number of features (alternating ry / rz blocks).

    A class rather than a function so that its repr, and hence the test ids, are stable.
    """

    def __call__(self, n_qubits: int, n_features: int) -> QuantumCircuit:
        reps = -(-n_features // n_qubits)
        return angle_feature_map(n_qubits, n_features, axes=("ry", "rz") * reps)

    def __repr__(self) -> str:
        return "ReuploadingMap()"


reuploading_map = ReuploadingMap()


def one_qubit_model() -> tuple[QuantumCircuit, ParameterVector, ParameterVector]:
    x, w = ParameterVector("x", 1), ParameterVector("w", 2)
    qc = QuantumCircuit(1)
    qc.ry(x[0], 0)
    qc.ry(w[0], 0)
    qc.rz(w[1], 0)
    return qc, x, w


def data_1d(n: int = 30) -> tuple[np.ndarray, np.ndarray]:
    X = np.linspace(-1.0, 1.0, n).reshape(-1, 1)
    return X, np.sin(2.0 * X[:, 0]) + 0.5


def data_2d(n: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n, 2))
    return X, np.cos(2.0 * X[:, 0]) + X[:, 1]


def mse_of_mean(y: np.ndarray) -> float:
    return float(np.mean((y - y.mean()) ** 2))


# --------------------------------------------------------------------------------------------
# learning
# --------------------------------------------------------------------------------------------


def test_doctests() -> None:
    result = doctest.testmod(learners, optionflags=doctest.ELLIPSIS)
    assert result.attempted > 0
    assert result.failed == 0


def test_fits_1d_regression_better_than_mean() -> None:
    X, y = data_1d()
    model = QNNRegressor(n_qubits=2, max_iter=40, random_state=0).fit(X, y)
    mse = float(np.mean((model.predict(X) - y) ** 2))
    assert mse < 0.2 * mse_of_mean(y)
    assert model.n_features_in_ == 1
    assert model.weights_.shape == (5,)
    assert len(model.readout_) == 2
    assert 1 <= model.n_iter_ <= 40
    assert len(model.loss_curve_) == model.n_iter_
    # Adam keeps the best iterate: the training loss went down.
    assert min(model.loss_curve_) < model.loss_curve_[0]


def test_fits_2d_regression_better_than_mean() -> None:
    X, y = data_2d()
    model = QNNRegressor(n_qubits=2, max_iter=40, random_state=1).fit(X, y)
    mse = float(np.mean((model.predict(X) - y) ** 2))
    assert mse < 0.5 * mse_of_mean(y)


def test_circuit_regressor_fits() -> None:
    qc, x, w = one_qubit_model()
    X, y = data_1d()
    model = CircuitRegressor(qc, x, w, random_state=0).fit(X, y)
    assert model.score(X, y) > 0.9
    assert model.feature_capacity == 1


def test_readout_is_weighted_least_squares() -> None:
    X, y = data_2d()
    sw = np.random.default_rng(3).uniform(0.5, 2.0, len(y))
    model = QNNRegressor(n_qubits=2, max_iter=5, random_state=0).fit(X, y, sample_weight=sw)
    a, b = model.readout_
    outputs = (model.predict(X) - b) / a
    design = np.column_stack([outputs, np.ones_like(outputs)]) * np.sqrt(sw)[:, None]
    reference, *_ = np.linalg.lstsq(design, y * np.sqrt(sw), rcond=None)
    np.testing.assert_allclose([a, b], reference, rtol=1e-8, atol=1e-10)


def test_constant_outputs_give_zero_slope() -> None:
    X = np.ones((10, 2))
    y = np.arange(10.0)
    sw = np.linspace(1.0, 2.0, 10)
    model = QNNRegressor(n_qubits=2, max_iter=2, random_state=0).fit(X, y, sample_weight=sw)
    assert model.readout_[0] == 0.0
    np.testing.assert_allclose(model.predict(X), np.average(y, weights=sw))


def test_constant_target() -> None:
    X, _ = data_1d(10)
    model = QNNRegressor(n_qubits=2, max_iter=3, random_state=0).fit(X, np.full(10, 2.5))
    np.testing.assert_allclose(model.predict(X), 2.5)


def test_input_scaling_none_passes_angles_through() -> None:
    qc, x, w = one_qubit_model()
    X = np.linspace(0.0, np.pi, 12).reshape(-1, 1)
    y = X[:, 0] ** 2
    weights = np.array([0.3, -0.2])
    model = CircuitRegressor(qc, x, w, input_scaling=None, max_iter=0, initial_weights=weights).fit(
        X, y
    )
    model_minmax = CircuitRegressor(qc, x, w, max_iter=0, initial_weights=weights).fit(X, y)
    # X already spans [0, pi], so minmax scaling is the identity map here.
    np.testing.assert_allclose(model.predict(X), model_minmax.predict(X), atol=1e-12)
    # Outside the training range the two differ only when the scaling is not the identity.
    model_shifted = CircuitRegressor(
        qc, x, w, input_scaling=None, max_iter=0, initial_weights=weights
    ).fit(X + 1.0, y)
    assert not np.allclose(model_shifted.predict(X + 1.0), model.predict(X + 1.0))


def test_minmax_constant_feature_maps_to_zero() -> None:
    qc, x, w = one_qubit_model()
    X = np.full((5, 1), 7.0)
    model = CircuitRegressor(qc, x, w, max_iter=0, initial_weights=[0.0, 0.0])
    model.fit(X, np.arange(5.0))
    np.testing.assert_allclose(model._scale_inputs(np.array([[3.0], [9.0]])), 0.0)


def test_max_iter_zero_uses_initial_weights() -> None:
    X, y = data_2d(12)
    w0 = np.linspace(-1.0, 1.0, 5)
    model = QNNRegressor(n_qubits=2, max_iter=0, initial_weights=w0).fit(X, y)
    np.testing.assert_array_equal(model.weights_, w0)
    assert model.n_iter_ == 0
    assert model.loss_curve_ == []
    # Only the readout fit ran: one circuit execution per row.
    assert model.usage_.circuit_executions == 12
    assert model.usage_.gradient_evaluations == 0


# --------------------------------------------------------------------------------------------
# determinism, sample weights, mini-batches, optimisers
# --------------------------------------------------------------------------------------------


def test_deterministic_given_random_state() -> None:
    X, y = data_2d()
    a = QNNRegressor(n_qubits=2, max_iter=10, random_state=5).fit(X, y)
    b = QNNRegressor(n_qubits=2, max_iter=10, random_state=5).fit(X, y)
    c = QNNRegressor(n_qubits=2, max_iter=10, random_state=6).fit(X, y)
    np.testing.assert_array_equal(a.weights_, b.weights_)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    assert a.usage_ == b.usage_
    assert not np.allclose(a.weights_, c.weights_)
    # Refitting the same object gives the same result.
    np.testing.assert_array_equal(a.fit(X, y).weights_, b.weights_)


def test_random_state_instance() -> None:
    X, y = data_2d(10)
    a = QNNRegressor(n_qubits=2, max_iter=2, random_state=np.random.RandomState(0)).fit(X, y)
    b = QNNRegressor(n_qubits=2, max_iter=2, random_state=np.random.RandomState(0)).fit(X, y)
    np.testing.assert_array_equal(a.weights_, b.weights_)


def test_zero_weight_rows_equal_removed_rows() -> None:
    X, y = data_2d(30)
    X = X.copy()
    X[:5] *= 10.0  # rows outside the range of the others: they must not affect the scaling
    sw = np.ones(30)
    sw[:5] = 0.0
    weighted = QNNRegressor(n_qubits=2, max_iter=8, random_state=0).fit(X, y, sample_weight=sw)
    removed = QNNRegressor(n_qubits=2, max_iter=8, random_state=0).fit(X[5:], y[5:])
    np.testing.assert_allclose(weighted.predict(X), removed.predict(X), rtol=1e-10, atol=1e-12)
    # Zero-weight rows cost no circuit executions.
    assert weighted.usage_.circuit_executions == removed.usage_.circuit_executions


def test_integer_weights_equal_repeated_rows() -> None:
    X, y = data_2d(15)
    sw = np.random.default_rng(2).integers(1, 4, size=15).astype(float)
    weighted = QNNRegressor(n_qubits=2, max_iter=8, random_state=0).fit(X, y, sample_weight=sw)
    reps = sw.astype(int)
    repeated = QNNRegressor(n_qubits=2, max_iter=8, random_state=0).fit(
        np.repeat(X, reps, axis=0), np.repeat(y, reps)
    )
    np.testing.assert_allclose(weighted.predict(X), repeated.predict(X), rtol=1e-7, atol=1e-9)


def test_sample_weight_changes_the_fit() -> None:
    X, y = data_2d(30)
    heavy = X[:, 0] > 0
    sw = np.where(heavy, 1.0, 1e-6)
    # Fixed circuit weights: the weighted readout is the least-squares fit on the heavy rows.
    plain = QNNRegressor(n_qubits=2, max_iter=0, random_state=0).fit(X, y)
    weighted = QNNRegressor(n_qubits=2, max_iter=0, random_state=0).fit(X, y, sample_weight=sw)
    assert weighted.readout_ != plain.readout_
    # The weights also steer the trained circuit weights.
    trained = QNNRegressor(n_qubits=2, max_iter=5, random_state=0)
    trained_weighted = clone(trained).fit(X, y, sample_weight=sw)
    assert not np.allclose(trained_weighted.weights_, trained.fit(X, y).weights_)
    err_plain = np.mean((plain.predict(X[heavy]) - y[heavy]) ** 2)
    err_weighted = np.mean((weighted.predict(X[heavy]) - y[heavy]) ** 2)
    assert err_weighted < err_plain


def test_all_zero_sample_weight_raises() -> None:
    X, y = data_1d(5)
    with pytest.raises(ValueError, match=r"non-zero|positive sum"):
        QNNRegressor(n_qubits=2, max_iter=1).fit(X, y, sample_weight=np.zeros(5))


def test_negative_sample_weight_raises() -> None:
    X, y = data_1d(5)
    with pytest.raises(ValueError, match=r"(?i)negative"):
        QNNRegressor(n_qubits=2, max_iter=1).fit(X, y, sample_weight=-np.ones(5))


def test_spsa_path() -> None:
    X, y = data_1d()
    model = QNNRegressor(n_qubits=2, optimizer="spsa", max_iter=60, random_state=0).fit(X, y)
    assert model.score(X, y) > 0.8
    assert model.n_iter_ == 60
    assert model.usage_.gradient_evaluations == 0
    # 5 calibration pairs + 2 per iteration + final evaluations, all full-batch, + readout.
    assert model.usage_.circuit_executions >= (2 * 5 + 2 * 60 + 1 + 1) * len(y)


def test_cobyla_and_lbfgs_paths() -> None:
    X, y = data_1d(20)
    cobyla = QNNRegressor(n_qubits=2, optimizer="cobyla", max_iter=30, random_state=0).fit(X, y)
    assert cobyla.usage_.gradient_evaluations == 0
    assert cobyla.score(X, y) > 0.5
    lbfgs = QNNRegressor(n_qubits=2, optimizer="lbfgs", max_iter=15, random_state=0).fit(X, y)
    assert lbfgs.usage_.gradient_evaluations > 0
    assert lbfgs.score(X, y) > 0.8


def test_optimizer_instance_keeps_its_settings() -> None:
    X, y = data_1d(15)
    opt = Adam(max_iter=3, n_iter_no_change=None)
    model = QNNRegressor(n_qubits=2, optimizer=opt, max_iter=40, random_state=0).fit(X, y)
    assert model.n_iter_ == 3
    assert opt.get_params()["max_iter"] == 3  # the instance itself is not modified


def test_learning_rate_applies_to_adam() -> None:
    X, y = data_1d(15)
    slow = QNNRegressor(n_qubits=2, max_iter=3, learning_rate_init=1e-6, random_state=0).fit(X, y)
    fast = QNNRegressor(n_qubits=2, max_iter=3, learning_rate_init=0.3, random_state=0).fit(X, y)
    assert np.max(np.abs(slow.weights_ - fast.weights_)) > 1e-3
    initial = QNNRegressor(n_qubits=2, max_iter=0, random_state=0).fit(X, y).weights_
    np.testing.assert_allclose(slow.weights_, initial, atol=1e-4)


def test_mini_batches() -> None:
    X, y = data_2d(40)
    full = QNNRegressor(n_qubits=2, max_iter=10, random_state=0).fit(X, y)
    a = QNNRegressor(n_qubits=2, max_iter=10, batch_size=8, random_state=0).fit(X, y)
    b = QNNRegressor(n_qubits=2, max_iter=10, batch_size=8, random_state=0).fit(X, y)
    np.testing.assert_array_equal(a.weights_, b.weights_)
    assert a.usage_.circuit_executions < full.usage_.circuit_executions
    # batch_size at least the number of rows is full-batch training.
    big = QNNRegressor(n_qubits=2, max_iter=10, batch_size=100, random_state=0).fit(X, y)
    np.testing.assert_array_equal(big.weights_, full.weights_)


def test_mini_batches_with_spsa() -> None:
    X, y = data_1d(30)
    model = QNNRegressor(
        n_qubits=2, optimizer="spsa", max_iter=40, batch_size=10, random_state=0
    ).fit(X, y)
    assert np.all(np.isfinite(model.predict(X)))
    assert model.score(X, y) > 0.5


# --------------------------------------------------------------------------------------------
# gradient of the training loss
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [None, 4])
def test_training_gradient_matches_finite_differences(batch_size: int | None) -> None:
    qc, x, w, obs = build_qcnn(3, 3)
    compiled = StatevectorEngine().compile(qc, obs, (*x, *w))
    rng = np.random.default_rng(0)
    angles = rng.uniform(0.0, np.pi, size=(9, 3))
    target = rng.uniform(-1.0, 1.0, size=9)
    sw = rng.uniform(0.5, 2.0, size=9)
    objective = _WeightedMSE(compiled, angles, target, sw, batch_size, rng)
    weights = rng.uniform(-np.pi, np.pi, size=len(w))
    value, gradient = objective.value_and_gradient(weights)
    assert value == pytest.approx(objective.value(weights), abs=1e-12)
    eps = 1e-6
    numeric = np.array(
        [
            (objective.value(weights + eps * e) - objective.value(weights - eps * e)) / (2 * eps)
            for e in np.eye(len(w))
        ]
    )
    np.testing.assert_allclose(gradient, numeric, rtol=1e-5, atol=1e-7)
    # Independent reference for the value.
    rows = objective.rows
    values = np.column_stack([angles[rows], np.tile(weights, (rows.size, 1))])
    out = compiled.expectation(values)
    expected = np.sum(sw[rows] * (out - target[rows]) ** 2) / np.sum(sw[rows])
    assert value == pytest.approx(expected, rel=1e-12)


def test_resample_draws_new_rows() -> None:
    qc, x, w, obs = build_qcnn(2, 2)
    compiled = StatevectorEngine().compile(qc, obs, (*x, *w))
    rng = np.random.default_rng(0)
    objective = _WeightedMSE(compiled, rng.uniform(size=(20, 2)), np.zeros(20), np.ones(20), 5, rng)
    seen = {tuple(objective.rows)}
    for _ in range(5):
        objective.resample()
        assert objective.rows.size == 5
        seen.add(tuple(objective.rows))
    assert len(seen) > 1


# --------------------------------------------------------------------------------------------
# engines
# --------------------------------------------------------------------------------------------


def test_primitive_engine_matches_statevector_engine() -> None:
    X, y = data_2d(8)
    common = {"n_qubits": 2, "max_iter": 3, "random_state": 0}
    sv = QNNRegressor(**common).fit(X, y)
    prim = QNNRegressor(**common, estimator=StatevectorEstimator()).fit(X, y)
    assert type(prim._compiled).__name__ == "PrimitiveCompiledCircuit"
    np.testing.assert_allclose(prim.weights_, sv.weights_, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(prim.predict(X), sv.predict(X), rtol=1e-8, atol=1e-10)
    assert prim.usage_ == sv.usage_


def test_expectation_engine_used_as_is() -> None:
    X, y = data_1d(10)
    engine = StatevectorEngine(max_batch_size=3)
    a = QNNRegressor(n_qubits=2, max_iter=3, estimator=engine, random_state=0).fit(X, y)
    b = QNNRegressor(n_qubits=2, max_iter=3, random_state=0).fit(X, y)
    np.testing.assert_allclose(a.predict(X), b.predict(X), atol=1e-12)


def test_pass_manager_with_primitive() -> None:
    X, y = data_1d(6)
    pm = generate_preset_pass_manager(optimization_level=0, basis_gates=["rz", "ry", "cx", "rx"])
    model = QNNRegressor(
        n_qubits=2, max_iter=2, estimator=StatevectorEstimator(), pass_manager=pm, random_state=0
    ).fit(X, y)
    reference = QNNRegressor(n_qubits=2, max_iter=2, random_state=0).fit(X, y)
    np.testing.assert_allclose(model.predict(X), reference.predict(X), atol=1e-8)


def test_precision_without_primitive_raises() -> None:
    X, y = data_1d(5)
    with pytest.raises(ValueError, match="only apply to a Qiskit Estimator"):
        QNNRegressor(n_qubits=2, max_iter=1, precision=0.01).fit(X, y)


def test_invalid_estimator_type_raises() -> None:
    X, y = data_1d(5)
    with pytest.raises(TypeError, match="estimator must be None"):
        QNNRegressor(n_qubits=2, max_iter=1, estimator="aer").fit(X, y)


def test_gradient_unavailable_suggests_spsa() -> None:
    x, w = ParameterVector("x", 1), Parameter("w")
    qc = QuantumCircuit(2)
    qc.ry(x[0], 0)
    qc.crx(w, 0, 1)  # not a Pauli rotation: no parameter-shift gradient
    obs = SparsePauliOp("ZI")
    X, y = data_1d(6)
    model = CircuitRegressor(qc, x, [w], obs, estimator=StatevectorEstimator(), random_state=0)
    with pytest.raises(NotSupportedError, match="optimizer='spsa'"):
        model.fit(X, y)
    model.set_params(optimizer="spsa", max_iter=3).fit(X, y)
    assert np.all(np.isfinite(model.predict(X)))


# --------------------------------------------------------------------------------------------
# usage accounting
# --------------------------------------------------------------------------------------------


def test_usage_counts_training_and_prediction() -> None:
    X, y = data_1d(10)
    model = QNNRegressor(n_qubits=2, max_iter=4, random_state=0).fit(X, y)
    after_fit = model.usage_.copy()
    assert after_fit.gradient_evaluations >= 4 * 10
    model.predict(X[:3])
    assert model.usage_.expectation_evaluations == after_fit.expectation_evaluations + 3
    assert model.usage_.circuit_executions == after_fit.circuit_executions + 3


# --------------------------------------------------------------------------------------------
# clone, deepcopy, pickle, attach
# --------------------------------------------------------------------------------------------


def test_clone_shares_backend_objects() -> None:
    estimator = StatevectorEstimator()
    pm = generate_preset_pass_manager(optimization_level=0, basis_gates=["rz", "ry", "cx"])
    model = QNNRegressor(n_qubits=2, estimator=estimator, pass_manager=pm, random_state=0)
    cloned = clone(model)
    assert cloned.estimator is estimator
    assert cloned.pass_manager is pm
    assert cloned.get_params()["n_qubits"] == 2
    assert not hasattr(cloned, "weights_")
    opt = SPSA(max_iter=2)
    cloned_opt = clone(model.set_params(optimizer=opt))
    assert cloned_opt.optimizer is not opt
    assert cloned_opt.optimizer.get_params() == opt.get_params()


def test_clone_keeps_metadata_routing_requests() -> None:
    with config_context(enable_metadata_routing=True):
        model = QNNRegressor().set_fit_request(sample_weight=True)
        cloned = clone(model)
    assert cloned.get_metadata_routing().fit.requests["sample_weight"] is True


def test_deepcopy_shares_backend_and_still_predicts() -> None:
    estimator = StatevectorEstimator()
    X, y = data_1d(6)
    model = QNNRegressor(n_qubits=2, max_iter=2, estimator=estimator, random_state=0).fit(X, y)
    copied = copy.deepcopy(model)
    assert copied.estimator is estimator
    assert copied.weights_ is not model.weights_
    np.testing.assert_allclose(copied.predict(X), model.predict(X), atol=1e-12)


def test_pickle_round_trip_without_backend() -> None:
    X, y = data_2d(12)
    model = QNNRegressor(n_qubits=2, max_iter=3, random_state=0).fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    assert restored.usage_.circuit_executions > 0


def test_pickle_drops_backend_and_attach_restores() -> None:
    X, y = data_2d(12)
    estimator = StatevectorEstimator()
    model = QNNRegressor(
        n_qubits=2, max_iter=3, estimator=estimator, precision=0.0, random_state=0
    ).fit(X, y)
    expected = model.predict(X)
    state = model.__getstate__()
    assert state["estimator"] is None
    assert state["pass_manager"] is None
    assert "_compiled" not in state

    restored = pickle.loads(pickle.dumps(model))
    assert restored.estimator is None
    with pytest.raises(QascadeError, match=r"attach\(estimator=\.\.\.\)"):
        restored.predict(X)
    # attach() selects the built-in simulator; precision only applies to a primitive.
    np.testing.assert_allclose(restored.attach().predict(X), expected, atol=1e-10)
    restored.attach(estimator=StatevectorEstimator())
    np.testing.assert_allclose(restored.predict(X), expected, atol=1e-10)
    assert isinstance(restored.estimator, StatevectorEstimator)


def test_pickle_unfitted_model_with_backend() -> None:
    model = QNNRegressor(n_qubits=2, estimator=StatevectorEstimator())
    restored = pickle.loads(pickle.dumps(model))
    assert restored.estimator is None
    assert not restored._backend_detached


def test_attach_returns_self_and_refit_clears_detached_state() -> None:
    X, y = data_1d(6)
    model = QNNRegressor(n_qubits=2, max_iter=1, estimator=StatevectorEngine(), random_state=0)
    restored = pickle.loads(pickle.dumps(model.fit(X, y)))
    assert restored._backend_detached
    restored.fit(X, y)  # a new fit needs no attach
    assert np.all(np.isfinite(restored.predict(X)))
    assert model.attach(StatevectorEngine()) is model


# --------------------------------------------------------------------------------------------
# QCNN options and custom circuits
# --------------------------------------------------------------------------------------------


def test_feature_capacity() -> None:
    assert QNNRegressor(n_qubits=3).feature_capacity == 3
    assert QNNRegressor(n_qubits=3, feature_map=reuploading_map).feature_capacity is None
    qc, x, w = one_qubit_model()
    assert CircuitRegressor(qc, x, w).feature_capacity == 1


def test_fewer_features_than_qubits() -> None:
    X, y = data_1d(12)
    model = QNNRegressor(n_qubits=3, max_iter=3, random_state=0).fit(X, y)
    assert model.n_features_in_ == 1
    assert np.all(np.isfinite(model.predict(X)))


def test_qcnn_options_change_the_circuit() -> None:
    X, y = data_2d(10)
    unshared = QNNRegressor(n_qubits=4, share_weights=False, max_iter=1, random_state=0)
    assert unshared.fit(X, y).weights_.size == qcnn_ansatz(4, share_weights=False).num_parameters
    deeper = QNNRegressor(n_qubits=4, depth=1, conv_reps=2, max_iter=1, random_state=0)
    assert deeper.fit(X, y).weights_.size == qcnn_ansatz(4, depth=1, conv_reps=2).num_parameters
    # depth=1 on 4 qubits leaves two readout qubits.
    assert deeper._observable == SparsePauliOp.from_sparse_list(
        [("Z", [1], 0.5), ("Z", [3], 0.5)], 4
    )


def test_custom_feature_map_and_ansatz() -> None:
    def ansatz(n_qubits: int) -> QuantumCircuit:
        w = ParameterVector("theta", n_qubits)
        qc = QuantumCircuit(n_qubits)
        for q in range(n_qubits):
            qc.ry(w[q], q)
        qc.cx(0, 1)
        return qc

    X, y = data_2d(20)
    model = QNNRegressor(
        n_qubits=2, feature_map=reuploading_map, ansatz=ansatz, max_iter=20, random_state=0
    )
    model.fit(np.column_stack([X, X[:, :1] ** 2]), y)
    assert model.weights_.shape == (2,)
    # No readout metadata: mean Z over all qubits.
    assert model._observable == SparsePauliOp.from_sparse_list(
        [("Z", [0], 0.5), ("Z", [1], 0.5)], 2
    )


def test_custom_observable() -> None:
    X, y = data_1d(10)
    obs = SparsePauliOp("XZ")
    model = QNNRegressor(n_qubits=2, observable=obs, max_iter=2, random_state=0).fit(X, y)
    assert model._observable is obs


def test_circuit_regressor_default_observable_uses_metadata() -> None:
    qc, x, w, _ = build_qcnn(3, 2)
    model = CircuitRegressor(qc, x, w, max_iter=1, random_state=0).fit(*data_2d(8))
    assert model._observable == SparsePauliOp.from_sparse_list([("Z", [2], 1.0)], 3)


# --------------------------------------------------------------------------------------------
# errors
# --------------------------------------------------------------------------------------------


def test_too_many_features_for_angle_map() -> None:
    X = np.zeros((4, 3))
    with pytest.raises(ValueError, match="feature_capacity"):
        QNNRegressor(n_qubits=2, max_iter=1).fit(X, np.arange(4.0))


def test_circuit_regressor_feature_count_mismatch() -> None:
    qc, x, w = one_qubit_model()
    with pytest.raises(ValueError, match="X has 2 features but the circuit has 1"):
        CircuitRegressor(qc, x, w, max_iter=1).fit(np.zeros((4, 2)), np.arange(4.0))


def test_circuit_regressor_parameter_errors() -> None:
    qc, x, w = one_qubit_model()
    X, y = data_1d(5)
    with pytest.raises(ValueError, match="both feature and weight"):
        CircuitRegressor(qc, x, [w[0], w[1], x[0]], max_iter=1).fit(X, y)
    with pytest.raises(ValueError, match="neither feature nor weight"):
        CircuitRegressor(qc, x, [w[0]], max_iter=1).fit(X, y)
    with pytest.raises(ValueError, match="repeated"):
        CircuitRegressor(qc, x, [w[0], w[0], w[1]], max_iter=1).fit(X, y)
    with pytest.raises(TypeError, match="Parameter objects only"):
        CircuitRegressor(qc, x, [w[0], "w1"], max_iter=1).fit(X, y)
    with pytest.raises(TypeError, match=r"sequence of qiskit.circuit.Parameter"):
        CircuitRegressor(qc, x[0], w, max_iter=1).fit(X, y)
    with pytest.raises(TypeError, match=r"sequence of qiskit.circuit.Parameter"):
        CircuitRegressor(qc, x, 3, max_iter=1).fit(X, y)


def test_initial_weights_errors() -> None:
    X, y = data_1d(5)
    with pytest.raises(ValueError, match=r"shape \(5,\)"):
        QNNRegressor(n_qubits=2, initial_weights=np.zeros(3)).fit(X, y)
    with pytest.raises(ValueError, match="NaN or infinite"):
        QNNRegressor(n_qubits=2, initial_weights=[0, 0, 0, np.nan, 0]).fit(X, y)


def test_unknown_optimizer_name() -> None:
    X, y = data_1d(5)
    with pytest.raises(ValueError, match="Unknown optimizer"):
        QNNRegressor(n_qubits=2, optimizer="sgd").fit(X, y)


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"max_iter": -1}, "max_iter"),
        ({"batch_size": 0}, "batch_size"),
        ({"input_scaling": "standard"}, "input_scaling"),
        ({"learning_rate_init": 0.0}, "learning_rate_init"),
        ({"optimizer": 3}, "optimizer"),
        ({"feature_map": 3}, "feature_map"),
        ({"conv_reps": 0}, "conv_reps"),
    ],
)
def test_invalid_parameters(params: dict[str, Any], match: str) -> None:
    X, y = data_1d(5)
    with pytest.raises(InvalidParameterError, match=match):
        QNNRegressor(n_qubits=2, **params).fit(X, y)


def test_bad_callables() -> None:
    X, y = data_1d(5)

    def not_a_circuit(n_qubits: int, n_features: int) -> Any:
        return "circuit"

    def wrong_width(n_qubits: int, n_features: int) -> QuantumCircuit:
        return angle_feature_map(n_qubits + 1, n_features)

    def too_many_parameters(n_qubits: int, n_features: int) -> QuantumCircuit:
        return angle_feature_map(n_qubits, n_qubits)

    def clashing_ansatz(n_qubits: int) -> QuantumCircuit:
        return qcnn_ansatz(n_qubits, parameter_prefix="x")

    with pytest.raises(TypeError, match="feature_map must return a QuantumCircuit"):
        QNNRegressor(n_qubits=2, feature_map=not_a_circuit).fit(X, y)
    with pytest.raises(ValueError, match="circuit on 3 qubits"):
        QNNRegressor(n_qubits=2, feature_map=wrong_width).fit(X, y)
    with pytest.raises(ValueError, match="exactly one parameter per feature"):
        QNNRegressor(n_qubits=2, feature_map=too_many_parameters).fit(X, y)
    with pytest.raises(ValueError, match="share parameter names"):
        QNNRegressor(n_qubits=2, ansatz=clashing_ansatz).fit(X, y)


def test_predict_before_fit_and_wrong_width() -> None:
    from sklearn.exceptions import NotFittedError

    with pytest.raises(NotFittedError):
        QNNRegressor().predict(np.zeros((2, 2)))
    X, y = data_2d(8)
    model = QNNRegressor(n_qubits=2, max_iter=1, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((2, 3)))


# --------------------------------------------------------------------------------------------
# boosting with the default quantum weak learner
# --------------------------------------------------------------------------------------------


def test_boosted_regressor_with_default_learner() -> None:
    from qascade.boosting import QNNBoostRegressor

    rng = np.random.default_rng(0)
    X = rng.uniform(-1.0, 1.0, size=(40, 3))
    y = np.sin(2.0 * X[:, 0]) + 0.5 * X[:, 1] * X[:, 2]
    model = QNNBoostRegressor(n_estimators=3, random_state=0).fit(X, y)
    pred = model.predict(X)
    assert pred.shape == (40,)
    assert np.all(np.isfinite(pred))
    assert np.mean((pred - y) ** 2) < mse_of_mean(y)
    first = model.estimators_[0][0]
    assert isinstance(first, QNNRegressor)
    assert model.n_circuit_executions_ > 0
    assert model.usage_.circuit_executions == model.n_circuit_executions_


def test_boosted_classifier_on_moons() -> None:
    from qascade.boosting import QNNBoostClassifier

    X, y = make_moons(100, noise=0.1, random_state=0)
    model = QNNBoostClassifier(
        weak_learner=QNNRegressor(max_iter=20), n_estimators=5, random_state=0
    ).fit(X, y)
    assert model.score(X, y) > 0.75
    proba = model.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


# --------------------------------------------------------------------------------------------
# scikit-learn conformance
# --------------------------------------------------------------------------------------------

EXPECTED_FAILED_CHECKS = {
    "check_regressors_train": (
        "a two-qubit circuit is a deliberately weak learner and does not reach R^2 > 0.5 on "
        "the check's 10-feature data with one informative feature"
    ),
}


@parametrize_with_checks(
    [
        QNNRegressor(n_qubits=2, max_iter=5, feature_map=reuploading_map, random_state=0),
        QNNRegressor(
            n_qubits=2,
            max_iter=5,
            ansatz="hardware_efficient",
            depth=2,
            reuploading=2,
            feature_map=reuploading_map,
            random_state=0,
        ),
    ],
    expected_failed_checks=lambda est: EXPECTED_FAILED_CHECKS,
)
def test_sklearn_compatible_estimator(estimator: Any, check: Any) -> None:
    check(estimator)


# --------------------------------------------------------------------------------------------
# concurrent use of one fitted learner
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("estimator", [None, StatevectorEstimator()], ids=["builtin", "primitive"])
def test_concurrent_predict_attributes_usage_exactly(estimator: Any) -> None:
    X, y = data_2d(8)
    model = QNNRegressor(n_qubits=2, max_iter=2, random_state=0, estimator=estimator).fit(X, y)
    before = model.usage_.copy()
    expected = model.predict(X)
    single = model.usage_.circuit_executions - before.circuit_executions
    assert single == len(X)

    n_calls = 40
    start = model.usage_.copy()
    compiled_start = model._get_compiled().usage.copy()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: model.predict(X), range(n_calls)))
    for result in results:
        np.testing.assert_allclose(result, expected)
    assert model.usage_.circuit_executions - start.circuit_executions == n_calls * single
    assert model.usage_.expectation_evaluations - start.expectation_evaluations == n_calls * len(X)
    compiled_end = model._get_compiled().usage
    assert compiled_end.circuit_executions - compiled_start.circuit_executions == n_calls * single


# --------------------------------------------------------------------------------------------
# clip_inputs
# --------------------------------------------------------------------------------------------


def _clip_model(**kwargs: Any) -> tuple[QNNRegressor, np.ndarray]:
    X, y = data_1d(20)
    return QNNRegressor(n_qubits=2, max_iter=3, random_state=0, **kwargs).fit(X, y), X


def test_clip_inputs_default_is_false_and_unchanged() -> None:
    model, X = _clip_model()
    assert model.get_params()["clip_inputs"] is False
    outside = np.array([[-3.0], [-1.2], [1.5], [4.0]])
    unclipped = QNNRegressor(n_qubits=2, max_iter=3, random_state=0, clip_inputs=False)
    np.testing.assert_array_equal(
        unclipped.fit(X, data_1d(20)[1]).predict(outside), model.predict(outside)
    )


def test_clip_inputs_clamps_to_training_extremes() -> None:
    model, X = _clip_model(clip_inputs=True)
    low, high = X.min(), X.max()
    below = model.predict(np.array([[low - 0.5], [low - 7.0]]))
    above = model.predict(np.array([[high + 0.5], [high + 7.0]]))
    np.testing.assert_array_equal(below, np.repeat(model.predict([[low]]), 2))
    np.testing.assert_array_equal(above, np.repeat(model.predict([[high]]), 2))


def test_clip_inputs_leaves_in_range_predictions_alone() -> None:
    clipped, X = _clip_model(clip_inputs=True)
    plain, _ = _clip_model()
    np.testing.assert_array_equal(clipped.predict(X), plain.predict(X))
    mid = np.linspace(X.min(), X.max(), 7).reshape(-1, 1)
    np.testing.assert_array_equal(clipped.predict(mid), plain.predict(mid))


def test_clip_inputs_circuit_regressor() -> None:
    qc, x, w = one_qubit_model()
    X, y = data_1d(15)
    model = CircuitRegressor(qc, x, w, max_iter=2, clip_inputs=True, random_state=0).fit(X, y)
    np.testing.assert_array_equal(model.predict([[-5.0]]), model.predict([[X.min()]]))


def test_clip_inputs_requires_minmax_scaling() -> None:
    X, y = data_1d(10)
    with pytest.raises(ValueError, match="clip_inputs"):
        QNNRegressor(n_qubits=2, input_scaling=None, clip_inputs=True).fit(X, y)
    with pytest.raises(InvalidParameterError):
        QNNRegressor(n_qubits=2, clip_inputs="yes").fit(X, y)  # type: ignore[arg-type]


def test_clip_inputs_params_and_clone() -> None:
    model = QNNRegressor(n_qubits=2, clip_inputs=True)
    assert clone(model).clip_inputs is True
    assert model.set_params(clip_inputs=False).get_params()["clip_inputs"] is False


def test_pickle_from_before_clip_inputs_loads_as_false() -> None:
    model, X = _clip_model()
    state = model.__getstate__()
    del state["clip_inputs"]
    old = QNNRegressor.__new__(QNNRegressor)
    old.__setstate__(state)
    assert old.clip_inputs is False
    assert old.get_params()["clip_inputs"] is False
    np.testing.assert_array_equal(old.predict(X), model.predict(X))
    assert clone(old).clip_inputs is False


def test_pickle_from_before_reuploading_loads_as_one() -> None:
    model, X = _clip_model()
    state = model.__getstate__()
    del state["reuploading"]
    old = QNNRegressor.__new__(QNNRegressor)
    old.__setstate__(state)
    assert old.get_params()["reuploading"] == 1
    np.testing.assert_array_equal(old.predict(X), model.predict(X))
    assert clone(old).reuploading == 1


@pytest.mark.parametrize("batch_size", [None, 40])
def test_fit_with_batch_collapse_matches_per_row_fit(batch_size, monkeypatch):
    rng = np.random.default_rng(5)
    X = rng.uniform(-1, 1, size=(120, 3))
    y = np.sin(2 * X[:, 0]) + 0.3 * X[:, 1]
    sw = rng.uniform(0.5, 2.0, size=120)

    def fit(factor):
        monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", factor)
        model = QNNRegressor(n_qubits=3, max_iter=8, batch_size=batch_size, random_state=0)
        return model.fit(X, y, sample_weight=sw)

    collapsed, per_row = fit(0.0), fit(1e18)
    np.testing.assert_allclose(collapsed.weights_, per_row.weights_, rtol=0, atol=1e-8)
    np.testing.assert_allclose(collapsed.predict(X), per_row.predict(X), rtol=0, atol=1e-8)
    assert collapsed.usage_ == per_row.usage_


# --------------------------------------------------------------------------------------------
# hardware-efficient ansatz, data re-uploading and the registry
# --------------------------------------------------------------------------------------------


def test_default_circuit_is_unchanged_by_reuploading_parameter() -> None:
    X, y = data_2d(30)
    base = QNNRegressor(n_qubits=3, max_iter=8, random_state=0).fit(X, y)
    explicit = QNNRegressor(n_qubits=3, reuploading=1, max_iter=8, random_state=0).fit(X, y)
    np.testing.assert_array_equal(base.weights_, explicit.weights_)
    np.testing.assert_array_equal(base.predict(X), explicit.predict(X))
    qc = explicit._build(2)[0]
    assert qc.metadata == base._build(2)[0].metadata
    old = angle_feature_map(3, 2).compose(qcnn_ansatz(3))
    assert [i.operation.name for i in qc.data] == [i.operation.name for i in old.data]
    assert [qc.find_bit(q).index for i in qc.data for q in i.qubits] == [
        old.find_bit(q).index for i in old.data for q in i.qubits
    ]


def test_qnn_regressor_hardware_efficient_fits() -> None:
    X, y = data_2d(40)
    model = QNNRegressor(
        n_qubits=3, ansatz="hardware_efficient", depth=1, max_iter=40, random_state=0
    ).fit(X, y)
    assert model.weights_.shape == (2 * 3 * 2,)
    assert model._build(2)[0].count_ops()["cz"] == 2
    assert np.mean((model.predict(X) - y) ** 2) < mse_of_mean(y)
    default_depth = QNNRegressor(
        n_qubits=2, ansatz="hardware_efficient", max_iter=2, random_state=0
    ).fit(X, y)
    assert default_depth.weights_.shape == (3 * 2 * 2,)


@pytest.mark.parametrize("params", [{"conv_reps": 2}, {"share_weights": False}])
def test_hardware_efficient_rejects_qcnn_only_parameters(params: dict[str, Any]) -> None:
    X, y = data_2d(10)
    model = QNNRegressor(n_qubits=2, ansatz="hardware_efficient", max_iter=1, **params)
    with pytest.raises(ValueError, match="only apply to the 'qcnn' ansatz"):
        model.fit(X, y)


def test_reuploading_fits_and_keeps_feature_parameters() -> None:
    X, y = data_2d(40)
    model = QNNRegressor(
        n_qubits=2,
        ansatz="hardware_efficient",
        depth=3,
        reuploading=3,
        max_iter=40,
        random_state=0,
    ).fit(X, y)
    # Same weights as without re-uploading; the two feature parameters appear three times.
    assert model.weights_.shape == (4 * 2 * 2,)
    assert len(model._build(2)[0].parameters) == 2 + 16
    assert model._build(2)[0].count_ops()["ry"] == 3 * 2 + 4 * 2
    assert np.mean((model.predict(X) - y) ** 2) < mse_of_mean(y)


def test_reuploading_errors() -> None:
    X, y = data_2d(10)
    with pytest.raises(ValueError, match="'qcnn' ansatz does not support re-uploading"):
        QNNRegressor(n_qubits=2, reuploading=2, max_iter=1).fit(X, y)
    with pytest.raises(ValueError, match="larger than the 2 blocks"):
        QNNRegressor(n_qubits=2, ansatz="hardware_efficient", reuploading=3, max_iter=1).fit(X, y)
    with pytest.raises(InvalidParameterError):
        QNNRegressor(reuploading=0).fit(X, y)


def test_reuploaded_training_gradient_matches_finite_differences() -> None:
    # Data enters after trainable gates, so the engine must not use batch collapse.
    model = QNNRegressor(n_qubits=3, ansatz="hardware_efficient", depth=2, reuploading=2)
    qc, x, w, obs = model._build(3)
    compiled = StatevectorEngine().compile(qc, obs, (*x, *w))
    rng = np.random.default_rng(0)
    rows = 40  # at least 4 * 2**3, so collapse would be attempted
    angles = rng.uniform(0.0, np.pi, size=(rows, 3))
    target = rng.uniform(-1.0, 1.0, size=rows)
    objective = _WeightedMSE(compiled, angles, target, np.ones(rows), None, rng)
    weights = rng.uniform(-np.pi, np.pi, size=len(w))
    _value, gradient = objective.value_and_gradient(weights)
    eps = 1e-6
    numeric = np.array(
        [
            (objective.value(weights + eps * e) - objective.value(weights - eps * e)) / (2 * eps)
            for e in np.eye(len(w))
        ]
    )
    np.testing.assert_allclose(gradient, numeric, rtol=1e-5, atol=1e-7)
    # And the same objective evaluated per row (no collapse possible) agrees.
    full = np.column_stack([angles, np.tile(weights, (rows, 1))])
    per_row = compiled.value_and_gradient(full, list(range(3, 3 + len(w))))[1]
    out = compiled.expectation(full)
    expected = 2.0 * ((out - target) @ per_row) / rows
    np.testing.assert_allclose(gradient, expected, rtol=1e-9, atol=1e-12)


def test_registered_names_work_in_learner(monkeypatch: pytest.MonkeyPatch) -> None:
    from qascade import circuits

    monkeypatch.setattr(circuits, "_ANSATZE", dict(circuits._ANSATZE))
    monkeypatch.setattr(circuits, "_FEATURE_MAPS", dict(circuits._FEATURE_MAPS))
    circuits.register_ansatz("my_he", lambda n: circuits.hardware_efficient_ansatz(n, depth=1))
    circuits.register_feature_map("my_map", angle_feature_map)
    X, y = data_2d(20)
    model = QNNRegressor(
        n_qubits=2, ansatz="my_he", feature_map="my_map", max_iter=3, random_state=0
    ).fit(X, y)
    assert model.weights_.shape == (2 * 2 * 2,)
    assert model.feature_capacity == 2
    # A registered ansatz with segments supports re-uploading too.
    circuits.register_ansatz("my_he2", lambda n: circuits.hardware_efficient_ansatz(n, depth=2))
    again = QNNRegressor(n_qubits=2, ansatz="my_he2", reuploading=2, max_iter=1).fit(X, y)
    assert again._build(2)[0].metadata["reuploading"] == 2


def test_clone_and_grid_search_over_ansatz_and_reuploading() -> None:
    from sklearn.model_selection import GridSearchCV

    model = QNNRegressor(n_qubits=2, ansatz="hardware_efficient", reuploading=2, depth=2)
    copy = clone(model)
    assert copy.get_params() == model.get_params()
    assert copy.reuploading == 2
    X, y = data_2d(24)
    search = GridSearchCV(
        QNNRegressor(n_qubits=2, max_iter=3, random_state=0),
        {"ansatz": ["qcnn", "hardware_efficient"], "reuploading": [1, 2]},
        cv=2,
        error_score=np.nan,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X, y)
    # Only qcnn with reuploading=2 fails.
    for p, s in zip(
        search.cv_results_["params"], search.cv_results_["mean_test_score"], strict=True
    ):
        assert bool(np.isnan(s)) == (p["ansatz"] == "qcnn" and p["reuploading"] == 2)
    assert search.best_params_["ansatz"] in {"qcnn", "hardware_efficient"}


# --------------------------------------------------------------------------------------------
# ZZ and IQP feature maps (derived feature parameters)
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("feature_map", ["zz", "iqp"])
@pytest.mark.parametrize("ansatz", ["qcnn", "hardware_efficient"])
@pytest.mark.parametrize("input_scaling", ["minmax", None])
def test_pairwise_feature_maps_fit_and_predict(
    feature_map: str, ansatz: str, input_scaling: str | None
) -> None:
    X, y = data_2d(30)
    model = QNNRegressor(
        n_qubits=3,
        feature_map=feature_map,
        ansatz=ansatz,
        depth=1 if ansatz == "hardware_efficient" else None,
        input_scaling=input_scaling,
        max_iter=15,
        random_state=0,
    ).fit(X, y)
    assert model._n_feature_parameters == 2 + 1  # two features and their product
    pred = model.predict(X)
    assert pred.shape == (30,)
    assert np.all(np.isfinite(pred))
    assert np.mean((pred - y) ** 2) < mse_of_mean(y)
    assert model.feature_capacity == 3


def test_pairwise_feature_map_uses_scaled_products() -> None:
    X, y = data_2d(20)
    model = QNNRegressor(n_qubits=2, feature_map="zz", max_iter=1, random_state=0).fit(X, y)
    scaled = model._scale_inputs(X[:4])
    derived = model._derive_parameters(scaled)
    np.testing.assert_allclose(derived[:, 2], (np.pi - scaled[:, 0]) * (np.pi - scaled[:, 1]))
    # predict agrees with evaluating the circuit by hand at the derived values.
    compiled = model._get_compiled()
    values = np.column_stack([derived, np.tile(model.weights_, (4, 1))])
    out = compiled.expectation(values)
    slope, intercept = model.readout_
    np.testing.assert_allclose(model.predict(X[:4]), slope * out + intercept)


def test_pairwise_feature_map_with_reuploading_reuses_derived_parameters() -> None:
    X, y = data_2d(24)
    model = QNNRegressor(
        n_qubits=2,
        feature_map="iqp",
        ansatz="hardware_efficient",
        depth=2,
        reuploading=2,
        max_iter=10,
        random_state=0,
    ).fit(X, y)
    circuit = model._circuit
    assert len(circuit.parameters) == 3 + 3 * 2 * 2
    assert circuit.count_ops()["h"] == 2 * 2  # the map is applied twice
    assert "feature_transform" in circuit.metadata
    assert np.mean((model.predict(X) - y) ** 2) < mse_of_mean(y)


def test_pairwise_feature_map_batch_collapse_gradient_matches_per_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The data part still precedes every trainable gate, so batch collapse applies.
    qnn = QNNRegressor(n_qubits=3, feature_map="zz")
    qc, x, w, obs = qnn._build(3)
    transform = qc.metadata["feature_transform"]
    compiled = StatevectorEngine().compile(qc, obs, (*x, *w))
    rng = np.random.default_rng(1)
    rows = 40
    angles = transform(rng.uniform(0.0, np.pi, size=(rows, 3)))
    target = rng.uniform(-1.0, 1.0, size=rows)
    objective = _WeightedMSE(compiled, angles, target, np.ones(rows), None, rng)
    weights = rng.uniform(-np.pi, np.pi, size=len(w))
    values = objective._values(weights)
    position, needed = compiled._needed(tuple(objective.wrt))
    assert compiled._can_collapse(values, position, needed, _statevector._constant_columns(values))
    monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", 0.0)
    value, gradient = objective.value_and_gradient(weights)
    monkeypatch.setattr(_statevector, "_COLLAPSE_ROWS_PER_AMPLITUDE", 1e18)
    value_rows, gradient_rows = objective.value_and_gradient(weights)
    assert value == pytest.approx(value_rows, abs=1e-12)
    np.testing.assert_allclose(gradient, gradient_rows, rtol=0, atol=1e-10)
    eps = 1e-6
    numeric = np.array(
        [
            (objective.value(weights + eps * e) - objective.value(weights - eps * e)) / (2 * eps)
            for e in np.eye(len(w))
        ]
    )
    np.testing.assert_allclose(gradient, numeric, rtol=1e-5, atol=1e-7)


def test_pairwise_feature_map_pickle_round_trip() -> None:
    X, y = data_2d(24)
    model = QNNRegressor(n_qubits=3, feature_map="zz", max_iter=5, random_state=0).fit(X, y)
    loaded = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    assert loaded._feature_transform == model._feature_transform


def test_angle_feature_map_has_no_transform_and_is_unchanged() -> None:
    X, y = data_2d(24)
    model = QNNRegressor(n_qubits=3, max_iter=6, random_state=0).fit(X, y)
    assert model._feature_transform is None
    assert "feature_transform" not in model._circuit.metadata
    assert model._n_feature_parameters == 2
    # A pickle from before the hook has no attribute and predicts as before.
    expected = model.predict(X)
    del model._feature_transform
    np.testing.assert_array_equal(model.predict(X), expected)


def test_pairwise_feature_map_errors_and_options() -> None:
    from functools import partial

    from qascade.circuits import zz_feature_map

    X = np.random.default_rng(0).uniform(size=(10, 4))
    y = X.sum(axis=1)
    with pytest.raises(ValueError, match="'zz' feature map of a 3-qubit"):
        QNNRegressor(n_qubits=3, feature_map="zz", max_iter=1).fit(X, y)
    with pytest.raises(ValueError, match="'iqp' feature map of a 3-qubit"):
        QNNRegressor(n_qubits=3, feature_map="iqp", max_iter=1).fit(X, y)
    # Options through functools.partial; a transform whose width disagrees is rejected.
    fm = partial(zz_feature_map, reps=1, entanglement="linear")
    model = QNNRegressor(n_qubits=4, feature_map=fm, max_iter=2, random_state=0).fit(X, y)
    assert model._circuit.count_ops()["h"] == 4
    pickle.loads(pickle.dumps(model)).predict(X)

    def bad_map(n_qubits: int, n_features: int) -> QuantumCircuit:
        qc = zz_feature_map(n_qubits, n_features)
        qc.metadata = {"feature_transform": lambda a: a}
        return qc

    with pytest.raises(ValueError, match="as many parameters as its feature_transform"):
        QNNRegressor(n_qubits=3, feature_map=bad_map, max_iter=1).fit(X[:, :3], y)


def test_clone_and_grid_search_over_pairwise_feature_maps() -> None:
    from sklearn.model_selection import GridSearchCV

    model = QNNRegressor(n_qubits=2, feature_map="zz")
    assert clone(model).get_params() == model.get_params()
    X, y = data_2d(24)
    search = GridSearchCV(
        QNNRegressor(n_qubits=2, max_iter=3, random_state=0),
        {"feature_map": ["angle", "zz", "iqp"]},
        cv=2,
    )
    search.fit(X, y)
    assert len(search.cv_results_["params"]) == 3
    assert not np.isnan(search.cv_results_["mean_test_score"]).any()
