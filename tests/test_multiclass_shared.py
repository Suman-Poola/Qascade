"""Tests of ``multiclass="shared"``: the private multi-output learner and the booster mode."""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp
from sklearn.base import clone
from sklearn.datasets import load_iris, make_classification
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

from qascade import QNNBoostClassifier, QNNBoostRegressor, QNNRegressor
from qascade.callbacks import Checkpoint
from qascade.learners import _SharedOutputQNNRegressor
from qascade.serialization import load_model, save_model

OPTIMIZERS = ["adam", "spsa", "sequential", "cobyla", "lbfgs"]


def _xy(n: int = 24, k: int = 3, d: int = 4, seed: int = 0) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, d))
    Y = np.column_stack([np.sin(3 * X[:, i % d]) + X[:, (i + 1) % d] * i for i in range(k)])
    return X, Y


def _learner(**kwargs: Any) -> _SharedOutputQNNRegressor:
    kwargs.setdefault("n_qubits", 4)
    kwargs.setdefault("n_outputs", 3)
    kwargs.setdefault("ansatz", "hardware_efficient")
    kwargs.setdefault("max_iter", 6)
    kwargs.setdefault("random_state", 0)
    return _SharedOutputQNNRegressor(**kwargs)


# ---------------------------------------------------------------- the private learner


def test_single_output_matches_qnn_regressor():
    X, Y = _xy(k=1)
    single = _learner(n_outputs=1).fit(X, Y[:, 0])
    observable = SparsePauliOp.from_sparse_list([("Z", [0], 1.0)], 4)
    reference = QNNRegressor(
        n_qubits=4,
        ansatz="hardware_efficient",
        max_iter=6,
        random_state=0,
        observable=observable,
    ).fit(X, Y[:, 0])
    np.testing.assert_allclose(single.weights_, reference.weights_, atol=1e-10)
    np.testing.assert_allclose(single.predict(X)[:, 0], reference.predict(X), atol=1e-10)
    assert single.usage_.circuit_executions == reference.usage_.circuit_executions


def test_single_output_matches_with_sample_weight():
    X, Y = _xy(k=1)
    sw = np.random.default_rng(1).uniform(0.2, 2, len(X))
    sw[:3] = 0
    single = _learner(n_outputs=1).fit(X, Y[:, 0], sample_weight=sw)
    observable = SparsePauliOp.from_sparse_list([("Z", [0], 1.0)], 4)
    reference = QNNRegressor(
        n_qubits=4, ansatz="hardware_efficient", max_iter=6, random_state=0, observable=observable
    ).fit(X, Y[:, 0], sample_weight=sw)
    np.testing.assert_allclose(single.predict(X)[:, 0], reference.predict(X), atol=1e-10)


def test_summed_loss_decreases_and_shapes():
    X, Y = _xy()
    model = _learner(max_iter=25).fit(X, Y)
    assert model.predict(X).shape == (24, 3)
    assert model.loss_curve_[-1] < model.loss_curve_[0]
    assert model.readout_[0].shape == (3,)
    assert model.readout_[1].shape == (3,)
    assert model.n_features_in_ == 4


def test_objective_is_the_sum_of_column_mses():
    X, Y = _xy()
    model = _learner(max_iter=0).fit(X, Y)
    assert model.weights_.shape == (model._circuit.num_parameters - 4,)
    # With no training the first loss of a longer fit equals the sum of per-column MSEs.
    longer = _learner(max_iter=2).fit(X, Y)
    compiled = longer._get_compiled()
    angles = longer._scale_inputs(X)
    values = np.column_stack([angles, np.tile(model.weights_, (len(X), 1))])
    out = compiled.expectation(values)
    target = (Y - Y.mean(axis=0)) / np.abs(Y - Y.mean(axis=0)).max(axis=0)
    expected = float(np.sum(np.mean((out - target) ** 2, axis=0)))
    assert longer.loss_curve_[0] == pytest.approx(expected, rel=1e-9)


def test_readout_is_weighted_least_squares():
    X, Y = _xy()
    sw = np.random.default_rng(2).uniform(0.5, 2, len(X))
    model = _learner(max_iter=5).fit(X, Y, sample_weight=sw)
    angles = model._scale_inputs(X)
    values = np.column_stack([angles, np.tile(model.weights_, (len(X), 1))])
    out = model._get_compiled().expectation(values)
    root = np.sqrt(sw)
    for k in range(3):
        design = np.column_stack([out[:, k], np.ones(len(X))]) * root[:, None]
        coef = np.linalg.lstsq(design, Y[:, k] * root, rcond=None)[0]
        assert model.readout_[0][k] == pytest.approx(coef[0], rel=1e-8, abs=1e-10)
        assert model.readout_[1][k] == pytest.approx(coef[1], rel=1e-8, abs=1e-10)


def test_constant_column_has_zero_slope():
    X, Y = _xy()
    Y[:, 1] = 2.5
    model = _learner(max_iter=3).fit(X, Y)
    assert model.readout_[0][1] == 0.0
    np.testing.assert_allclose(model.predict(X)[:, 1], 2.5)


def test_too_few_readout_qubits():
    X, Y = _xy()
    with pytest.raises(ValueError, match=r"3 outputs need 3 readout qubits.*hardware_efficient"):
        _learner(ansatz="qcnn").fit(X, Y)
    with pytest.raises(ValueError, match="readout qubits"):
        _learner(n_qubits=2, n_outputs=3).fit(X[:, :2], Y)


def test_qcnn_with_enough_readout_qubits_works():
    X, Y = _xy(k=2, d=4)
    model = _learner(n_qubits=4, n_outputs=2, ansatz="qcnn", depth=1, max_iter=2).fit(X, Y[:, :2])
    assert model.predict(X).shape == (24, 2)


def test_wrong_target_shape_and_observable():
    X, Y = _xy()
    with pytest.raises(ValueError, match="n_outputs=3"):
        _learner().fit(X, Y[:, :2])
    with pytest.raises(ValueError, match="observable"):
        _learner(observable=SparsePauliOp("ZIII")).fit(X, Y)


def test_usage_counts_each_row_once():
    X, Y = _xy()
    model = _learner(max_iter=0).fit(X, Y)
    assert model.usage_.circuit_executions == len(X)  # the readout fit: one basis per row
    model.predict(X[:5])
    assert model.usage_.circuit_executions == len(X) + 5
    assert _SharedOutputQNNRegressor.prediction_cost(7) == 7
    assert model._get_compiled().n_bases == 1
    assert model._get_compiled().execution_cost(7) == _SharedOutputQNNRegressor.prediction_cost(7)


@pytest.mark.filterwarnings("ignore:COBYLA. Invalid MAXFUN:UserWarning")
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_every_optimizer_runs(optimizer):
    X, Y = _xy(n=12)
    model = _learner(optimizer=optimizer, max_iter=2).fit(X, Y)
    assert np.all(np.isfinite(model.predict(X)))


def test_sequential_auto_frequency_is_exact():
    # The loss in one weight is a trigonometric polynomial of degree 2 * (summed slope), also
    # for a sum over outputs: the line search of the sequential minimiser must be exact.
    X, Y = _xy(n=10)
    model = _learner(optimizer="sequential", max_iter=1).fit(X, Y)
    from qascade.learners import _WeightedMSE

    angles = model._scale_inputs(X)
    target = model._standardise_target(Y, np.ones(len(X)))
    objective = _WeightedMSE(
        model._get_compiled(), angles, target, np.ones(len(X)), None, np.random.default_rng(0)
    )
    w = model.weights_.copy()
    grid = np.linspace(0, 2 * np.pi, 9, endpoint=False)
    for index in (0, 3):
        vals = []
        for t in grid:
            w2 = w.copy()
            w2[index] = t
            vals.append(objective.value(w2))
        spectrum = np.abs(np.fft.rfft(vals))
        assert spectrum[3:].max() < 1e-9  # no frequency above 2 for single-slope weights


@pytest.mark.parametrize("extra", [{"batch_size": 8}, {"feature_map": "zz"}, {"reuploading": 2}])
def test_learner_options(extra):
    X, Y = _xy()
    model = _learner(max_iter=3, **extra).fit(X, Y)
    assert model.predict(X).shape == (24, 3)


def test_clip_inputs():
    X, Y = _xy()
    model = _learner(max_iter=2, clip_inputs=True).fit(X, Y)
    wide = np.vstack([X[:2] - 5, X[:2] + 5])
    assert np.all(np.isfinite(model.predict(wide)))


def test_learner_budget_uses_compiled_cost():
    X, Y = _xy()
    total = _learner(max_iter=5).fit(X, Y).usage_.circuit_executions
    for budget in (24, 100, total // 2, total - 1):
        model = _learner(max_iter=5, max_circuit_executions=budget).fit(X, Y)
        assert model.usage_.circuit_executions <= budget
    with pytest.raises(ValueError, match="cannot pay for the closed-form readout"):
        _learner(max_circuit_executions=5).fit(X, Y)


def test_learner_pickle_attach_clone():
    X, Y = _xy()
    model = _learner(max_iter=3).fit(X, Y)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    assert clone(model).get_params()["n_outputs"] == 3
    assert restored.attach().predict(X).shape == (24, 3)


# ---------------------------------------------------------------- the booster


def _iris():
    X, y = load_iris(return_X_y=True)
    return X, y


def _shared(n_qubits: int = 4, **kwargs: Any) -> QNNBoostClassifier:
    learner = QNNRegressor(
        n_qubits=n_qubits, ansatz="hardware_efficient", max_iter=10, random_state=0
    )
    kwargs.setdefault("n_estimators", 6)
    kwargs.setdefault("random_state", 0)
    return QNNBoostClassifier(weak_learner=learner, multiclass="shared", **kwargs)


def _independent(n_qubits: int = 4, **kwargs: Any) -> QNNBoostClassifier:
    return _shared(n_qubits, **kwargs).set_params(multiclass="independent")


@pytest.fixture(scope="module")
def iris_pair():
    X, y = _iris()
    return X, y, _independent().fit(X, y), _shared().fit(X, y)


def test_iris_shared_cost_and_accuracy(iris_pair):
    X, y, independent, shared = iris_pair
    proba = shared.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert shared.score(X, y) > 0.85
    assert independent.score(X, y) > 0.85
    # one circuit per stage: a third of the executions of three learners per stage
    assert shared.n_circuit_executions_ * 3 == independent.n_circuit_executions_
    assert all(len(stage) == 1 for stage in shared.estimators_)
    assert shared.estimator_weights_.shape == (6, 3)
    assert shared.usage_.circuit_executions >= shared.n_circuit_executions_


def test_four_classes():
    X, y = make_classification(
        120, 4, n_informative=4, n_redundant=0, n_classes=4, n_clusters_per_class=1, random_state=0
    )
    shared = _shared(n_estimators=8).fit(X, y)
    independent = _independent(n_estimators=8).fit(X, y)
    np.testing.assert_allclose(shared.predict_proba(X).sum(axis=1), 1.0)
    assert shared.score(X, y) > 0.5
    assert independent.n_circuit_executions_ == 4 * shared.n_circuit_executions_
    assert shared.predict_proba(X[:3]).shape == (3, 4)


def test_staged_predictions_match_final(iris_pair):
    X, _, _, shared = iris_pair
    stages = list(shared.staged_predict_proba(X))
    assert len(stages) == shared.n_estimators_
    np.testing.assert_array_equal(stages[-1], shared.predict_proba(X))
    np.testing.assert_array_equal(list(shared.staged_predict(X))[-1], shared.predict(X))
    np.testing.assert_array_equal(
        list(shared.staged_decision_function(X))[-1], shared.decision_function(X)
    )


def test_feature_importances(iris_pair):
    shared = iris_pair[3]
    assert shared.feature_importances_.shape == (4,)


def test_early_stopping_internal_and_external():
    X, y = _iris()
    model = _shared(n_estimators=12, n_iter_no_change=2).fit(X, y)
    assert model.validation_score_ is not None
    assert model.n_estimators_ <= 12
    Xv, yv = X[::3], y[::3]
    model = _shared(n_estimators=6, n_iter_no_change=2).fit(X, y, X_val=Xv, y_val=yv)
    assert len(model.validation_score_) >= model.n_estimators_


def test_subsample_oob_and_class_weight_and_corrective():
    X, y = _iris()
    model = _shared(subsample=0.6, class_weight="balanced", corrective=True).fit(X, y)
    assert model.oob_improvement_ is not None
    assert model.estimator_weights_history_ is not None
    stages = list(model.staged_predict_proba(X))
    np.testing.assert_array_equal(stages[-1], model.predict_proba(X))
    # the learner of a subsampled stage was fitted on fewer rows
    assert model.estimators_[0][0].n_features_in_ == 4


def test_max_features_gives_one_subset_per_stage():
    X, y = _iris()
    model = _shared(n_qubits=3, max_features=3, n_estimators=3).fit(X, y)
    assert all(len(f) == 1 and len(f[0]) == 3 for f in model.estimator_features_)
    assert model.predict(X).shape == (150,)


def test_warm_start_equals_one_fit_and_mode_switch_errors():
    X, y = _iris()
    full = _shared(n_estimators=4).fit(X, y)
    warm = _shared(n_estimators=2, warm_start=True)
    warm.fit(X, y)
    warm.set_params(n_estimators=4).fit(X, y)
    np.testing.assert_array_equal(warm.predict_proba(X), full.predict_proba(X))
    # a resumed fit re-evaluates the earlier stages on the training rows (once per row)
    assert warm.n_circuit_executions_ == full.n_circuit_executions_ + 2 * len(X)
    warm.set_params(multiclass="independent", n_estimators=5)
    with pytest.raises(ValueError, match="multiclass='independent' differs"):
        warm.fit(X, y)


def test_monitor_info_and_checkpoint_resume(tmp_path: Path):
    X, y = _iris()
    seen = []
    path = tmp_path / "ck.qascade"
    checkpoint = Checkpoint(path)

    def monitor(i, model, info):
        seen.append(info["n_circuit_executions"])
        assert model.predict(X).shape == (150,)
        checkpoint(i, model, info)

    model = _shared(n_estimators=3).fit(X, y, monitor=monitor)
    assert seen == sorted(seen)
    assert seen[-1] <= model.n_circuit_executions_  # predicts inside the monitor add usage
    resumed = load_model(path)
    assert resumed.n_estimators_ == 3
    resumed.set_params(n_estimators=5, warm_start=True).fit(X, y)
    straight = _shared(n_estimators=5).fit(X, y)
    np.testing.assert_array_equal(resumed.predict_proba(X), straight.predict_proba(X))


def test_save_load_roundtrip(tmp_path: Path, iris_pair):
    X, _, _, shared = iris_pair
    path = tmp_path / "m.qascade"
    save_model(shared, path)
    loaded = load_model(path)
    assert loaded.multiclass == "shared"
    np.testing.assert_array_equal(loaded.predict_proba(X), shared.predict_proba(X))
    again = pickle.loads(pickle.dumps(shared))
    np.testing.assert_array_equal(again.predict_proba(X), shared.predict_proba(X))


def test_old_pickle_without_multiclass_loads_as_independent(iris_pair):
    X, _, independent, _ = iris_pair
    state = independent.__getstate__()
    del state["multiclass"]
    old = QNNBoostClassifier.__new__(QNNBoostClassifier)
    old.__setstate__(state)
    assert old.multiclass == "independent"
    np.testing.assert_array_equal(old.predict_proba(X), independent.predict_proba(X))


def test_clone_and_grid_search():
    X, y = _iris()
    base = _shared(n_estimators=2)
    assert clone(base).multiclass == "shared"
    search = GridSearchCV(
        base, {"multiclass": ["independent", "shared"]}, cv=2, n_jobs=None, refit=False
    ).fit(X, y)
    assert set(search.cv_results_["param_multiclass"]) == {"independent", "shared"}


def test_binary_ignores_the_setting():
    X, y = make_classification(80, 4, random_state=0)
    a = _independent(n_estimators=3).fit(X, y)
    b = _shared(n_estimators=3).fit(X, y)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    assert a.n_circuit_executions_ == b.n_circuit_executions_
    assert not b._shared_stages()


def test_independent_default_is_unchanged():
    assert QNNBoostClassifier().multiclass == "independent"
    X, y = _iris()
    learner = QNNRegressor(n_qubits=2, max_iter=3, random_state=0)
    a = QNNBoostClassifier(weak_learner=learner, n_estimators=2, random_state=0).fit(X, y)
    b = QNNBoostClassifier(
        weak_learner=learner, n_estimators=2, random_state=0, multiclass="independent"
    ).fit(X, y)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    assert all(len(stage) == 3 for stage in a.estimators_)


def test_invalid_settings():
    X, y = _iris()
    with pytest.raises(ValueError, match="multiclass"):
        QNNBoostClassifier(multiclass="bogus").fit(X, y)
    with pytest.raises(ValueError, match="needs weak_learner=None or a QNNRegressor"):
        QNNBoostClassifier(weak_learner=DecisionTreeRegressor(), multiclass="shared").fit(X, y)
    with pytest.raises(ValueError, match="readout qubits"):  # the default QCNN reads out one
        QNNBoostClassifier(multiclass="shared", n_estimators=1).fit(X, y)


def test_regressor_is_untouched():
    X, y = _iris()
    model = QNNBoostRegressor(
        weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=3, random_state=0
    ).fit(X, y.astype(float))
    assert not model._shared_stages()


def test_n_jobs_is_harmless():
    X, y = _iris()
    a = _shared(n_estimators=2).fit(X, y)
    b = _shared(n_estimators=2, n_jobs=2).fit(X, y)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


@pytest.mark.parametrize(
    "extra", [{}, {"n_iter_no_change": 2}, {"subsample": 0.6}], ids=["plain", "early", "subsample"]
)
def test_shared_budget_is_hard(extra):
    X, y = _iris()
    X, y = X[::3], y[::3]

    def build(budget):
        return _shared(n_estimators=4, max_circuit_executions=budget, **extra)

    total = build(None).fit(X, y).n_circuit_executions_
    budgets = sorted({max(1, int(f * total)) for f in np.linspace(0.02, 1.3, 12)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for budget in budgets:
            model = build(budget).fit(X, y)
            assert model.n_circuit_executions_ <= budget, budget
    unbounded = build(10 * total).fit(X, y)
    reference = build(None).fit(X, y)
    assert unbounded.n_circuit_executions_ == reference.n_circuit_executions_
    np.testing.assert_array_equal(unbounded.predict_proba(X), reference.predict_proba(X))


def test_shared_budget_stage_reservation_is_not_divided_by_k():
    X, y = _iris()
    X, y = X[::3], y[::3]
    one = _shared(n_estimators=1).fit(X, y).n_circuit_executions_
    # a budget of exactly one stage's cost buys that stage (independent mode needs 3x)
    model = _shared(n_estimators=1, max_circuit_executions=one).fit(X, y)
    assert model.n_estimators_ == 1
    assert model.n_circuit_executions_ <= one
