"""Edge cases of qascade.boosting: learner outputs, weights, RandomState, verbose, warm starts."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

import qascade.boosting as boosting
from qascade.boosting import QNNBoostClassifier, QNNBoostRegressor
from qascade.execution import ResourceUsage
from qascade.losses import MultinomialLoss, SquaredError


class ColumnRegressor(RegressorMixin, BaseEstimator):
    """Least-squares learner whose predictions are a single column of shape (n, 1)."""

    def fit(self, X, y, sample_weight=None):
        self.model_ = LinearRegression().fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.model_.predict(X).reshape(-1, 1)


class BadOutputRegressor(RegressorMixin, BaseEstimator):
    """Learner whose predictions have the wrong shape or non-finite values."""

    def __init__(self, mode="constant", fill=np.nan):
        self.mode = mode
        self.fill = fill

    def fit(self, X, y, sample_weight=None):
        return self

    def predict(self, X):
        n = X.shape[0]
        if self.mode == "two_columns":
            return np.zeros((n, 2))
        if self.mode == "short":
            return np.zeros(n - 1)
        return np.full(n, self.fill)


class CostedRegressor(RegressorMixin, BaseEstimator):
    """Least-squares learner that reports a fixed circuit cost per fit."""

    def __init__(self, cost=10):
        self.cost = cost

    def fit(self, X, y, sample_weight=None):
        self.model_ = LinearRegression().fit(X, y, sample_weight=sample_weight)
        self.usage_ = ResourceUsage(expectation_evaluations=1, circuit_executions=self.cost)
        return self

    def predict(self, X):
        return self.model_.predict(X)


def _regression(n_samples=60):
    return make_regression(n_samples=n_samples, n_features=3, noise=1.0, random_state=0)


def test_single_column_2d_predictions_are_accepted():
    X, y = _regression()
    column = QNNBoostRegressor(weak_learner=ColumnRegressor(), n_estimators=4).fit(X, y)
    flat = QNNBoostRegressor(weak_learner=LinearRegression(), n_estimators=4).fit(X, y)
    np.testing.assert_allclose(column.predict(X), flat.predict(X), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("mode", ["two_columns", "short"])
def test_weak_learner_with_wrong_output_shape_raises(mode):
    X, y = _regression()
    model = QNNBoostRegressor(weak_learner=BadOutputRegressor(mode=mode), n_estimators=2)
    with pytest.raises(ValueError, match="single-output regressor is required"):
        model.fit(X, y)


@pytest.mark.parametrize("fill", [np.nan, np.inf, -np.inf])
def test_weak_learner_with_non_finite_predictions_raises(fill):
    X, y = _regression()
    model = QNNBoostRegressor(
        weak_learner=BadOutputRegressor(mode="constant", fill=fill), n_estimators=2
    )
    with pytest.raises(ValueError, match="NaN or infinite predictions"):
        model.fit(X, y)


def test_zero_weight_split_part_raises():
    X, y = _regression(n_samples=20)
    # One weighted row: it lands in either the training or the validation part, which
    # then has zero total weight.
    sample_weight = np.zeros(20)
    sample_weight[0] = 1.0
    model = QNNBoostRegressor(
        weak_learner=DecisionTreeRegressor(max_depth=1),
        n_estimators=3,
        n_iter_no_change=2,
        random_state=0,
    )
    with pytest.raises(ValueError, match="zero total sample weight"):
        model.fit(X, y, sample_weight=sample_weight)


def test_predict_on_zero_rows_is_rejected():
    X, y = _regression()
    model = QNNBoostRegressor(weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=3)
    model.fit(X, y)
    with pytest.raises(ValueError, match="0 sample"):
        model.predict(np.zeros((0, X.shape[1])))
    with pytest.raises(ValueError, match="0 sample"):
        list(model.staged_predict(np.zeros((0, X.shape[1]))))


def test_random_state_instance_is_reproducible():
    X, y = _regression()
    kwargs = {"weak_learner": DecisionTreeRegressor(max_depth=2), "subsample": 0.6}
    a = QNNBoostRegressor(n_estimators=5, random_state=np.random.RandomState(0), **kwargs)
    b = QNNBoostRegressor(n_estimators=5, random_state=np.random.RandomState(0), **kwargs)
    np.testing.assert_array_equal(a.fit(X, y).predict(X), b.fit(X, y).predict(X))


def test_random_state_instance_advances_between_fits():
    X, y = _regression()
    rs = np.random.RandomState(0)
    model = QNNBoostRegressor(
        weak_learner=DecisionTreeRegressor(max_depth=2),
        n_estimators=5,
        subsample=0.6,
        random_state=rs,
    )
    first = model.fit(X, y).predict(X).copy()
    second = model.fit(X, y).predict(X)
    assert not np.array_equal(first, second)


def test_verbose_prints_stage_progress(capsys):
    X, y = _regression()
    QNNBoostRegressor(
        weak_learner=DecisionTreeRegressor(max_depth=2),
        n_estimators=3,
        subsample=0.5,
        verbose=1,
        random_state=0,
    ).fit(X, y)
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "QNNBoostRegressor: fitting stages 1..3"
    stage_lines = [line for line in out if line.startswith("stage ")]
    assert len(stage_lines) == 3
    assert all("train loss" in line and "circuit executions" in line for line in stage_lines)
    assert "oob improvement" in stage_lines[0]


def test_verbose_reports_early_stopping(capsys):
    X, y = _regression()
    model = QNNBoostRegressor(
        weak_learner=DecisionTreeRegressor(max_depth=2),
        n_estimators=10,
        n_iter_no_change=1,
        tol=1e9,  # no stage can beat the best validation loss by this margin
        verbose=1,
        random_state=0,
    ).fit(X, y)
    out = capsys.readouterr().out
    assert "val loss" in out
    assert "Early stopping: no improvement for 1 stages." in out
    assert model.n_estimators_ == 1


def test_verbose_reports_circuit_budget_stop(capsys):
    X, y = _regression()
    model = QNNBoostRegressor(
        weak_learner=CostedRegressor(cost=10),
        n_estimators=5,
        max_circuit_executions=15,
        verbose=1,
        random_state=0,
    ).fit(X, y)
    out = capsys.readouterr().out
    assert "Stopping before stage 3: 20 circuit executions used, budget 15." in out
    assert model.n_estimators_ == 2


def test_early_stopping_continues_with_warm_start():
    X, y = _regression(n_samples=100)
    kwargs = {
        "weak_learner": DecisionTreeRegressor(max_depth=2),
        "learning_rate": 0.5,
        "n_iter_no_change": 3,
        "validation_fraction": 0.2,
        "warm_start": True,
        "random_state": 0,
    }
    model = QNNBoostRegressor(n_estimators=6, **kwargs).fit(X, y)
    kept = model.n_estimators_
    first_weights = model.estimator_weights_.copy()
    warm = model.set_params(n_estimators=40).fit(X, y)
    assert warm.n_estimators_ >= kept
    assert warm.validation_score_.shape == (warm.n_estimators_,)
    assert len(warm.estimators_) == warm.n_estimators_
    # The stages kept from the first fit are unchanged.
    np.testing.assert_array_equal(warm.estimator_weights_[:kept], first_weights)


@pytest.mark.parametrize("candidate", ["worse", "non_finite"])
def test_corrective_step_keeps_weights_when_candidate_does_not_improve(monkeypatch, candidate):
    X, y = _regression()

    def fake_minimize(fun, x0, **kwargs):
        x = np.asarray(x0, dtype=float)
        bad = x + 1e6 if candidate == "worse" else np.full_like(x, np.nan)
        return type("Result", (), {"x": bad})()

    monkeypatch.setattr(boosting, "minimize", fake_minimize)
    model = QNNBoostRegressor(
        weak_learner=DecisionTreeRegressor(max_depth=2),
        n_estimators=4,
        learning_rate=0.4,
        loss="absolute_error",
        line_search=False,
        corrective=True,
        random_state=0,
    ).fit(X, y)
    # Without line search every stage weight is the learning rate; a rejected candidate
    # leaves them there.
    np.testing.assert_allclose(model.estimator_weights_, 0.4)


def test_corrective_early_stopping_truncates_weight_history():
    X, y = _regression(n_samples=100)
    model = QNNBoostRegressor(
        weak_learner=DecisionTreeRegressor(max_depth=2),
        n_estimators=40,
        learning_rate=0.5,
        corrective=True,
        n_iter_no_change=2,
        validation_fraction=0.2,
        random_state=0,
    ).fit(X, y)
    assert model.n_estimators_ < 40
    assert len(model.estimator_weights_history_) == model.n_estimators_
    np.testing.assert_array_equal(model.estimator_weights_, model.estimator_weights_history_[-1])


class TwoOutputSquaredError(SquaredError):
    """A regression loss declaring two raw-prediction columns (not a built-in loss)."""

    n_outputs = 2


def test_regressor_rejects_loss_with_several_outputs():
    X, y = _regression()
    model = QNNBoostRegressor(
        loss=TwoOutputSquaredError(), weak_learner=DecisionTreeRegressor(max_depth=1)
    )
    with pytest.raises(ValueError, match="one output column"):
        model.fit(X, y)


def test_regressor_rejects_classification_loss_instance():
    X, y = _regression()
    model = QNNBoostRegressor(loss=MultinomialLoss(n_classes=3))
    with pytest.raises(ValueError, match="cannot be used for regression"):
        model.fit(X, y)


def test_warm_start_rejects_different_classes():
    X = np.arange(30.0).reshape(-1, 1)
    y_two = (X[:, 0] > 14).astype(int)
    y_three = np.arange(30) % 3
    clf = QNNBoostClassifier(
        weak_learner=DecisionTreeRegressor(max_depth=1),
        n_estimators=2,
        warm_start=True,
        random_state=0,
    ).fit(X, y_two)
    clf.set_params(n_estimators=4)
    with pytest.raises(ValueError, match="warm_start=True needs the same classes"):
        clf.fit(X, y_three)


def test_default_learner_import_failure_is_explained(monkeypatch):
    real_import = boosting.importlib.import_module

    def broken_import(name, *args, **kwargs):
        if name == "qascade.learners":
            raise ImportError("simulated missing backend")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(boosting.importlib, "import_module", broken_import)
    X, y = _regression(n_samples=20)
    with pytest.raises(ImportError, match="could not be imported") as info:
        QNNBoostRegressor(n_estimators=2).fit(X, y)
    assert "simulated missing backend" in str(info.value)


def test_save_import_failure_is_explained(monkeypatch, tmp_path):
    X, y = _regression(n_samples=20)
    model = QNNBoostRegressor(weak_learner=DecisionTreeRegressor(max_depth=1), n_estimators=2)
    model.fit(X, y)
    real_import = boosting.importlib.import_module

    def broken_import(name, *args, **kwargs):
        if name == "qascade.serialization":
            raise ImportError("simulated missing serializer")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(boosting.importlib, "import_module", broken_import)
    with pytest.raises(ImportError, match="could not be imported"):
        model.save(tmp_path / "model.pkl")
