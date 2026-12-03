"""End-to-end tests: learners and boosters on Aer, fake IBM backends and IBM Runtime local mode.

Every model here is tiny (2 qubits, 16 rows, 2 to 3 stages, at most 3 iterations) so that the
whole file runs in seconds. Predictions of exact runs are compared with the built-in statevector
engine. Both engines minimise the same loss from the same starting weights, and the parameter-shift
gradients of the primitive engine agree with the adjoint gradients to about 1e-10 (see
tests/test_execution_primitive.py). A few Adam steps keep that gap far below the tolerances used
here: with StatevectorEstimator the predictions differ by about 5e-14.
"""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.transpiler import generate_preset_pass_manager
from sklearn.datasets import make_moons, make_regression

from qascade import QNNBoostClassifier, QNNBoostRegressor, QNNRegressor, load_model, save_model
from qascade.execution import ResourceUsage
from tests.test_execution_primitive import CountingEstimator

# Tolerance for exact runs against the built-in engine; see the module docstring.
EXACT_ATOL = 1e-7


def _regression_data(n: int = 16) -> tuple[np.ndarray, np.ndarray]:
    return make_regression(n, n_features=2, noise=0.1, random_state=0)


def _moons_data(n: int = 16) -> tuple[np.ndarray, np.ndarray]:
    return make_moons(n, noise=0.2, random_state=0)


def _aer_primitives():
    return pytest.importorskip("qiskit_aer.primitives")


def _aer_exact(seed: int = 1):
    """A fresh Aer estimator giving exact expectation values (precision 0)."""
    return _aer_primitives().EstimatorV2(options={"run_options": {"seed_simulator": seed}})


def _fake_backend():
    return pytest.importorskip("qiskit_ibm_runtime.fake_provider").FakeManilaV2()


def _assert_usage_positive(usage: ResourceUsage) -> None:
    assert usage.expectation_evaluations > 0
    assert usage.gradient_evaluations > 0
    assert usage.circuit_executions > 0


# --------------------------------------------------------------------------- learners


@pytest.mark.aer
def test_regressor_aer_exact_matches_statevector():
    X, y = _regression_data()
    builtin = QNNRegressor(n_qubits=2, max_iter=3, random_state=0).fit(X, y)
    model = QNNRegressor(
        n_qubits=2, max_iter=3, random_state=0, estimator=_aer_exact(), precision=0.0
    ).fit(X, y)
    pred, ref = model.predict(X), builtin.predict(X)
    assert pred.shape == (len(X),)
    assert np.all(np.isfinite(pred))
    np.testing.assert_allclose(pred, ref, rtol=0, atol=EXACT_ATOL)
    # The count is hardware-equivalent, so it does not depend on the engine.
    assert model.usage_ == builtin.usage_
    _assert_usage_positive(model.usage_)


@pytest.mark.aer
def test_regressor_aer_shots_is_seeded_and_uses_sampling():
    X, y = _regression_data()
    exact = QNNRegressor(n_qubits=2, max_iter=3, random_state=0).fit(X, y).predict(X)

    def fit_with_shots():
        return QNNRegressor(
            n_qubits=2, max_iter=3, random_state=0, estimator=_aer_exact(7), precision=0.05
        ).fit(X, y)

    first, second = fit_with_shots(), fit_with_shots()
    pred = first.predict(X)
    assert pred.shape == (len(X),)
    assert np.all(np.isfinite(pred))
    # Same seeds, same predictions.
    np.testing.assert_array_equal(pred, second.predict(X))
    # Shot noise at precision 0.05 moves the predictions, so the sampled path really ran.
    assert np.max(np.abs(pred - exact)) > EXACT_ATOL
    _assert_usage_positive(first.usage_)


@pytest.mark.aer
def test_regressor_counts_match_parameter_sets_and_predict_adds_one_per_row():
    X, y = _regression_data()
    counter = CountingEstimator(_aer_primitives().EstimatorV2())
    model = QNNRegressor(n_qubits=2, max_iter=3, random_state=0, estimator=counter).fit(X, y)
    # Every parameter set sent to the estimator is one hardware-equivalent execution.
    assert counter.total_sets == model.usage_.circuit_executions
    before = model.usage_.as_dict()
    model.predict(X)
    after = model.usage_.as_dict()
    # Predicting costs one expectation value, hence one execution, per row.
    assert after["expectation_evaluations"] - before["expectation_evaluations"] == len(X)
    assert after["gradient_evaluations"] == before["gradient_evaluations"]
    assert after["circuit_executions"] - before["circuit_executions"] == len(X)
    assert counter.total_sets == model.usage_.circuit_executions


@pytest.mark.aer
@pytest.mark.ibm
@pytest.mark.parametrize("construction", ["from_backend", "noise_model"])
def test_regressor_fake_backend_noise_model_with_pass_manager(construction):
    aer = _aer_primitives()
    backend = _fake_backend()
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0)
    if construction == "from_backend":
        estimator = aer.EstimatorV2.from_backend(
            backend, options={"run_options": {"seed_simulator": 2}}
        )
    else:
        from qiskit_aer.noise import NoiseModel

        estimator = aer.EstimatorV2(
            options={
                "backend_options": {"noise_model": NoiseModel.from_backend(backend)},
                "run_options": {"seed_simulator": 2},
            }
        )
    X, y = _regression_data()
    model = QNNRegressor(
        n_qubits=2,
        max_iter=2,
        random_state=0,
        estimator=estimator,
        pass_manager=pm,
        precision=0.05,
    ).fit(X, y)
    _assert_usage_positive(model.usage_)
    builtin = QNNRegressor(n_qubits=2, max_iter=2, random_state=0).fit(X, y)
    assert model.usage_ == builtin.usage_
    pred = model.predict(X)
    assert pred.shape == (len(X),)
    assert np.all(np.isfinite(pred))
    # Device noise and shot noise move the predictions away from the ideal ones.
    assert np.max(np.abs(pred - builtin.predict(X))) > EXACT_ATOL
    # Device noise and shot noise move the predictions away from the ideal ones.
    assert np.max(np.abs(pred - builtin.predict(X))) > EXACT_ATOL


@pytest.mark.aer
def test_booster_regressor_aer_exact_matches_statevector():
    X, y = _regression_data()

    def booster(estimator):
        learner = QNNRegressor(n_qubits=2, max_iter=3, estimator=estimator)
        return QNNBoostRegressor(weak_learner=learner, n_estimators=2, random_state=0).fit(X, y)

    model = booster(_aer_exact())
    builtin = booster(None)
    # Counted before predict, which also adds to usage_ but never to n_circuit_executions_.
    assert model.n_circuit_executions_ == model.usage_.circuit_executions
    assert model.n_circuit_executions_ == builtin.n_circuit_executions_ > 0
    pred = model.predict(X)
    assert pred.shape == (len(X),)
    assert np.all(np.isfinite(pred))
    assert model.n_circuit_executions_ == builtin.n_circuit_executions_
    np.testing.assert_allclose(pred, builtin.predict(X), rtol=0, atol=EXACT_ATOL)


@pytest.mark.aer
@pytest.mark.ibm
def test_classifier_fake_backend_with_pass_manager():
    aer = _aer_primitives()
    backend = _fake_backend()
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0)
    estimator = aer.EstimatorV2.from_backend(
        backend, options={"run_options": {"seed_simulator": 3}}
    )
    X, y = _moons_data()
    learner = QNNRegressor(
        n_qubits=2, max_iter=2, estimator=estimator, pass_manager=pm, precision=0.05
    )
    model = QNNBoostClassifier(weak_learner=learner, n_estimators=2, random_state=0).fit(X, y)
    assert model.n_estimators_ == 2
    assert model.n_circuit_executions_ > 0
    assert model.n_circuit_executions_ == model.usage_.circuit_executions
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.all(np.isfinite(proba))
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)
    assert set(model.predict(X)) <= {0, 1}


# --------------------------------------------------------------------------- budgets


def _builtin_booster(n_estimators: int, **kwargs) -> QNNBoostRegressor:
    # The budget counts the same executions on every engine, so the built-in simulator is enough.
    learner = QNNRegressor(n_qubits=2, max_iter=2)
    return QNNBoostRegressor(
        weak_learner=learner, n_estimators=n_estimators, random_state=0, **kwargs
    )


def test_max_circuit_executions_stops_boosting_early():
    X, y = _regression_data()
    full = _builtin_booster(4).fit(X, y)
    assert full.n_estimators_ == 4
    one_stage = _builtin_booster(1).fit(X, y)
    # The budget pays for the first stage but not for a second: it is a hard cap.
    budget = one_stage.n_circuit_executions_ + 1
    capped = _builtin_booster(4, max_circuit_executions=budget).fit(X, y)
    assert capped.n_estimators_ == 1
    assert 0 < capped.n_circuit_executions_ <= budget
    assert capped.n_circuit_executions_ < full.n_circuit_executions_
    assert capped.n_circuit_executions_ == one_stage.n_circuit_executions_
    np.testing.assert_allclose(capped.predict(X), one_stage.predict(X), rtol=0, atol=1e-12)


def test_zero_budget_gives_baseline_model():
    X, y = _regression_data()
    model = _builtin_booster(3, max_circuit_executions=0).fit(X, y)
    assert model.n_estimators_ == 0
    assert model.n_circuit_executions_ == 0
    pred = model.predict(X)
    assert np.all(np.isfinite(pred))
    np.testing.assert_allclose(pred, pred[0])


# --------------------------------------------------------------------------- saving


@pytest.mark.aer
def test_save_and_load_booster_fitted_on_aer(tmp_path):
    X, y = _regression_data()
    learner = QNNRegressor(n_qubits=2, max_iter=3, estimator=_aer_exact())
    model = QNNBoostRegressor(weak_learner=learner, n_estimators=2, random_state=0).fit(X, y)
    before = model.predict(X)
    path = tmp_path / "aer_model.qascade"
    save_model(model, path)

    # Passing the backend again restores the same predictions for an exact estimator.
    restored = load_model(path, estimator=_aer_exact(seed=2))
    np.testing.assert_allclose(restored.predict(X), before, rtol=0, atol=1e-12)

    # attach() after loading does the same.
    attached = load_model(path)
    attached.attach(estimator=_aer_exact(seed=3))
    np.testing.assert_allclose(attached.predict(X), before, rtol=0, atol=1e-12)

    # Without a backend the built-in exact simulator is used, which agrees within tolerance.
    builtin = load_model(path)
    np.testing.assert_allclose(builtin.predict(X), before, rtol=0, atol=EXACT_ATOL)


# --------------------------------------------------------------------------- IBM Runtime local mode


@pytest.mark.ibm
@pytest.mark.slow
def test_ibm_runtime_local_mode_regressor():
    ibm_runtime = pytest.importorskip("qiskit_ibm_runtime")
    backend = _fake_backend()
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0)
    X, y = _regression_data(n=8)
    model = QNNRegressor(
        n_qubits=2,
        max_iter=1,
        random_state=0,
        estimator=ibm_runtime.EstimatorV2(mode=backend),
        pass_manager=pm,
        precision=0.05,
    ).fit(X, y)
    _assert_usage_positive(model.usage_)
    builtin = QNNRegressor(n_qubits=2, max_iter=1, random_state=0).fit(X, y)
    assert model.usage_ == builtin.usage_
    pred = model.predict(X)
    assert pred.shape == (len(X),)
    assert np.all(np.isfinite(pred))
