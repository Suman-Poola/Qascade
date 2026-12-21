"""Behavioural tests of qascade.boosting with classical weak learners (no quantum code)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.datasets import load_iris, make_classification, make_regression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import shuffle

from qascade.boosting import QNNBoostClassifier, QNNBoostRegressor, expected_failed_checks
from qascade.execution import ResourceUsage


class CountingRegressor(RegressorMixin, BaseEstimator):
    """Least-squares learner that reports a fixed circuit cost per fit, like a QCNN learner."""

    def __init__(self, cost=10, feature_capacity=None):
        self.cost = cost
        self.feature_capacity = feature_capacity

    def fit(self, X, y, sample_weight=None):
        self.model_ = LinearRegression().fit(X, y, sample_weight=sample_weight)
        self.usage_ = ResourceUsage(expectation_evaluations=1, circuit_executions=self.cost)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class PredictCountingRegressor(CountingRegressor):
    """Like CountingRegressor, but every predict call adds to the learner's usage_."""

    def predict(self, X):
        self.usage_ = self.usage_ + ResourceUsage(circuit_executions=self.cost)
        return super().predict(X)


@pytest.fixture(scope="module")
def regression_data():
    X, y = make_regression(n_samples=200, n_features=4, noise=5.0, random_state=0)
    return X, y


@pytest.fixture(scope="module")
def binary_data():
    return make_classification(
        n_samples=200, n_features=5, n_informative=3, flip_y=0.1, random_state=0
    )


def _tree(depth=3):
    return DecisionTreeRegressor(max_depth=depth)


def test_matches_sklearn_gradient_boosting_on_squared_error(regression_data):
    X, y = regression_data
    ours = QNNBoostRegressor(
        weak_learner=_tree(), n_estimators=30, learning_rate=0.1, random_state=0
    ).fit(X, y)
    ref = GradientBoostingRegressor(
        n_estimators=30, learning_rate=0.1, max_depth=3, random_state=0
    ).fit(X, y)
    # A least-squares tree's leaves are residual means, so the exact line search returns 1.
    np.testing.assert_allclose(ours.estimator_weights_, 0.1, rtol=1e-10)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), rtol=1e-9, atol=1e-9)
    # scikit-learn's train_score_ is the full squared error; ours is the half squared error.
    np.testing.assert_allclose(2 * ours.train_score_, ref.train_score_, rtol=1e-9)
    no_ls = QNNBoostRegressor(
        weak_learner=_tree(), n_estimators=30, learning_rate=0.1, line_search=False
    ).fit(X, y)
    np.testing.assert_allclose(no_ls.predict(X), ref.predict(X), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("cls", [QNNBoostRegressor, QNNBoostClassifier])
def test_corrective_training_loss_never_increases(cls, regression_data, binary_data):
    X, y = regression_data if cls is QNNBoostRegressor else binary_data
    kwargs = {"weak_learner": _tree(2), "n_estimators": 15, "learning_rate": 0.5, "random_state": 0}
    greedy = cls(**kwargs).fit(X, y)
    corrective = cls(corrective=True, corrective_l2=0.0, **kwargs).fit(X, y)
    # Adding a stage only adds a column to the re-optimised weights: non-increasing loss.
    assert np.all(np.diff(corrective.train_score_) <= 1e-10)
    assert corrective.train_score_[-1] <= greedy.train_score_[-1] + 1e-10
    assert len(corrective.estimator_weights_history_) == corrective.n_estimators_
    assert greedy.estimator_weights_history_ is None


def test_corrective_squared_error_is_least_squares(regression_data):
    X, y = regression_data
    model = QNNBoostRegressor(
        weak_learner=_tree(2), n_estimators=8, corrective=True, corrective_l2=0.0, random_state=0
    ).fit(X, y)
    outputs = np.column_stack(
        [
            est[0].predict(X[:, f[0]])
            for est, f in zip(model.estimators_, model.estimator_features_, strict=True)
        ]
    )
    expected = np.linalg.lstsq(outputs, y - model.init_raw_prediction_[0], rcond=None)[0]
    np.testing.assert_allclose(model.estimator_weights_[:, 0], expected, rtol=1e-6, atol=1e-8)


def test_early_stopping(regression_data):
    X, y = regression_data
    model = QNNBoostRegressor(
        weak_learner=_tree(4),
        n_estimators=300,
        learning_rate=0.5,
        n_iter_no_change=3,
        validation_fraction=0.2,
        random_state=0,
    ).fit(X, y)
    assert model.n_estimators_ < 300
    assert model.validation_score_.shape == (model.n_estimators_,)
    # The model is truncated to the stage with the best validation loss.
    assert np.argmin(model.validation_score_) == model.n_estimators_ - 1
    assert len(model.estimators_) == model.estimator_weights_.shape[0] == model.n_estimators_
    no_early = QNNBoostRegressor(weak_learner=_tree(), n_estimators=5).fit(X, y)
    assert no_early.validation_score_ is None


def test_early_stopping_classifier_is_stratified(binary_data):
    X, y = binary_data
    model = QNNBoostClassifier(
        weak_learner=_tree(), n_estimators=100, n_iter_no_change=2, random_state=0
    ).fit(X, y)
    assert 1 <= model.n_estimators_ <= 100
    assert np.argmin(model.validation_score_) == model.n_estimators_ - 1


def test_early_stopping_split_failure_explains_parameters():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 0, 1])  # the class with one member cannot be stratified
    with pytest.raises(ValueError, match="validation split for early stopping failed") as info:
        QNNBoostClassifier(
            weak_learner=_tree(1), n_estimators=3, n_iter_no_change=2, random_state=0
        ).fit(X, y)
    assert "3 samples" in str(info.value)
    assert "n_iter_no_change=None" in str(info.value)
    assert info.value.__cause__ is not None


def test_early_stopping_split_failure_with_two_samples():
    X = np.array([[0.0], [1.0]])
    y = np.array([0, 1])
    with pytest.raises(ValueError, match="validation split for early stopping failed"):
        QNNBoostClassifier(
            weak_learner=_tree(1), n_estimators=3, n_iter_no_change=2, random_state=0
        ).fit(X, y)


def test_early_stopping_regressor_split_failure_with_one_sample():
    with pytest.raises(ValueError, match="validation split for early stopping failed"):
        QNNBoostRegressor(
            weak_learner=_tree(1), n_estimators=3, n_iter_no_change=2, random_state=0
        ).fit(np.array([[0.0]]), np.array([1.0]))


def test_max_circuit_executions(regression_data):
    X, y = regression_data
    model = QNNBoostRegressor(
        weak_learner=CountingRegressor(cost=10),
        n_estimators=20,
        max_circuit_executions=35,
        random_state=0,
    ).fit(X, y)
    # Stages start at 0, 10, 20 and 30 executions; the fifth would start at 40 >= 35.
    assert model.n_estimators_ == 4
    assert model.n_circuit_executions_ == 40
    assert model.usage_ == ResourceUsage(expectation_evaluations=4, circuit_executions=40)
    # A zero budget leaves the constant initial model, which still predicts.
    zero = QNNBoostRegressor(weak_learner=CountingRegressor(), max_circuit_executions=0)
    zero.fit(X, y)
    assert zero.n_estimators_ == 0
    assert zero.usage_ is None
    np.testing.assert_allclose(zero.predict(X[:3]), np.mean(y))
    assert list(zero.staged_predict(X[:3])) == []


def _warm_booster(**kwargs):
    # A stage costs 10 (fit) plus 10 (the booster's own predict in the line search). A warm
    # fit also re-predicts the k old stages, 10 each.
    params = {
        "weak_learner": PredictCountingRegressor(cost=10),
        "warm_start": True,
        "random_state": 0,
    }
    return QNNBoostRegressor(**{**params, **kwargs})


def test_budget_ignores_predict_between_warm_fits(regression_data):
    X, y = regression_data
    model = _warm_booster(n_estimators=2, max_circuit_executions=130).fit(X, y)
    assert model.n_circuit_executions_ == 40
    for _ in range(20):
        model.predict(X)
    model.set_params(n_estimators=6).fit(X, y)
    # Spent before stage 6 is 40 + 20 (recompute) + 3 * 20 = 120 < 130, so stage 6 starts,
    # even though the 20 predicts added 400 to the learners' live usage.
    assert model.n_estimators_ == 6
    assert model.n_circuit_executions_ == 140
    assert model.usage_.circuit_executions == 140 + 20 * 2 * 10


def test_training_total_accumulates_and_usage_stays_live(regression_data):
    X, y = regression_data
    model = _warm_booster(n_estimators=2).fit(X, y)
    assert model.n_circuit_executions_ == model.usage_.circuit_executions == 40
    model.predict(X)  # two stages, 10 each, on the learners' own counters
    assert model.n_circuit_executions_ == 40
    model.set_params(n_estimators=3).fit(X, y)
    assert model.n_circuit_executions_ == 40 + 40  # fit 2 -> 3: recompute 20 + stage 20
    # usage_ is the learners' summed counters as of the end of this fit: it includes the
    # earlier predict (20), which n_circuit_executions_ does not.
    assert model.usage_.circuit_executions == 80 + 20
    model.predict(X)
    assert model.n_circuit_executions_ == 80
    assert sum(est.usage_.circuit_executions for st in model.estimators_ for est in st) == 130


def test_zero_budget_with_warm_start_and_predicts(regression_data):
    X, y = regression_data
    model = _warm_booster(n_estimators=3, max_circuit_executions=0).fit(X, y)
    assert model.n_estimators_ == 0
    assert model.n_circuit_executions_ == 0
    model.predict(X)
    model.fit(X, y)
    assert model.n_estimators_ == 0


def test_reload_then_warm_start_keeps_training_total(regression_data, tmp_path):
    from qascade.serialization import load_model, save_model

    X, y = regression_data
    model = _warm_booster(n_estimators=2).fit(X, y)
    model.predict(X)
    save_model(model, tmp_path / "m.zip")
    loaded = load_model(tmp_path / "m.zip")
    np.testing.assert_allclose(loaded.predict(X[:5]), model.predict(X[:5]))
    assert loaded.n_circuit_executions_ == 40
    loaded.set_params(n_estimators=3).fit(X, y)
    assert loaded.n_circuit_executions_ == 80


def test_model_without_training_total_attribute_still_continues(regression_data):
    # Models pickled before the training total existed fall back to their live usage.
    X, y = regression_data
    model = _warm_booster(n_estimators=2).fit(X, y)
    live = model.usage_.circuit_executions
    del model._training_executions
    model.set_params(n_estimators=3).fit(X, y)
    assert model.n_estimators_ == 3
    assert model.n_circuit_executions_ > live


def test_learner_without_usage_counts_as_zero(regression_data):
    X, y = regression_data
    model = QNNBoostRegressor(weak_learner=_tree(), n_estimators=5, max_circuit_executions=1).fit(
        X, y
    )
    assert model.n_estimators_ == 5
    assert model.n_circuit_executions_ == 0
    assert model.usage_ is None


@pytest.mark.parametrize("cls", [QNNBoostRegressor, QNNBoostClassifier])
def test_warm_start_equals_single_fit(cls, regression_data, binary_data):
    X, y = regression_data if cls is QNNBoostRegressor else binary_data
    kwargs = {"weak_learner": _tree(), "subsample": 0.7, "max_features": 2, "random_state": 3}
    single = cls(n_estimators=12, **kwargs).fit(X, y)
    warm = cls(n_estimators=5, warm_start=True, **kwargs).fit(X, y)
    first = [list(f[0]) for f in warm.estimator_features_]
    warm.set_params(n_estimators=12).fit(X, y)
    assert warm.n_estimators_ == 12
    assert [list(f[0]) for f in warm.estimator_features_[:5]] == first
    method = "predict" if cls is QNNBoostRegressor else "decision_function"
    np.testing.assert_array_equal(getattr(warm, method)(X), getattr(single, method)(X))
    np.testing.assert_array_equal(warm.train_score_, single.train_score_)
    np.testing.assert_array_equal(warm.oob_improvement_, single.oob_improvement_)
    with pytest.raises(ValueError, match="warm_start"):
        warm.set_params(n_estimators=3).fit(X, y)


def test_warm_start_with_corrective(regression_data):
    X, y = regression_data
    kwargs = {"weak_learner": _tree(2), "corrective": True, "random_state": 0}
    single = QNNBoostRegressor(n_estimators=10, **kwargs).fit(X, y)
    warm = QNNBoostRegressor(n_estimators=4, warm_start=True, **kwargs).fit(X, y)
    warm.set_params(n_estimators=10).fit(X, y)
    np.testing.assert_allclose(warm.predict(X), single.predict(X), rtol=1e-12, atol=1e-12)


def test_max_features_subsets():
    X, y = make_regression(n_samples=100, n_features=9, random_state=0)
    model = QNNBoostRegressor(
        weak_learner=_tree(), n_estimators=15, max_features=3, random_state=0
    ).fit(X, y)
    subsets = {tuple(f[0]) for f in model.estimator_features_}
    assert len(subsets) > 1  # redrawn every stage
    for (feats,) in model.estimator_features_:
        assert len(feats) == 3
        assert np.all(np.diff(feats) > 0)
        assert feats.max() < 9
    for max_features, expected in [("sqrt", 3), (0.5, 4), (1.0, 9), (None, 9)]:
        m = QNNBoostRegressor(weak_learner=_tree(), n_estimators=2, max_features=max_features)
        assert {len(f[0]) for f in m.fit(X, y).estimator_features_} == {expected}
    capped = QNNBoostRegressor(
        weak_learner=CountingRegressor(feature_capacity=2), n_estimators=3
    ).fit(X, y)
    assert {len(f[0]) for f in capped.estimator_features_} == {2}
    with pytest.raises(ValueError, match="number of features"):
        QNNBoostRegressor(weak_learner=_tree(), max_features=10).fit(X, y)
    with pytest.raises(ValueError, match="feature_capacity"):
        QNNBoostRegressor(weak_learner=CountingRegressor(feature_capacity=2), max_features=3).fit(
            X, y
        )


def test_multiclass_features_drawn_per_class():
    X, y = load_iris(return_X_y=True)
    model = QNNBoostClassifier(
        weak_learner=_tree(2), n_estimators=10, max_features=2, random_state=0
    ).fit(X, y)
    per_stage = [{tuple(f) for f in stage} for stage in model.estimator_features_]
    assert any(len(s) > 1 for s in per_stage)


@pytest.mark.parametrize("corrective", [False, True])
def test_staged_predict_consistency(corrective, regression_data):
    X, y = regression_data
    model = QNNBoostRegressor(
        weak_learner=_tree(2), n_estimators=10, corrective=corrective, random_state=0
    ).fit(X, y)
    staged = list(model.staged_predict(X))
    assert len(staged) == model.n_estimators_
    np.testing.assert_array_equal(staged[-1], model.predict(X))
    # Without subsampling, train_score_ is the training loss of the staged predictions.
    losses = [0.5 * np.mean((y - p) ** 2) for p in staged]
    np.testing.assert_allclose(losses, model.train_score_, rtol=1e-10)


@pytest.mark.parametrize("corrective", [False, True])
def test_classifier_staged_methods(corrective, binary_data):
    X, y = binary_data
    clf = QNNBoostClassifier(
        weak_learner=_tree(2), n_estimators=8, corrective=corrective, random_state=0
    ).fit(X, y)
    staged_dec = list(clf.staged_decision_function(X))
    staged_proba = list(clf.staged_predict_proba(X))
    staged_pred = list(clf.staged_predict(X))
    assert len(staged_dec) == len(staged_proba) == len(staged_pred) == clf.n_estimators_
    np.testing.assert_array_equal(staged_dec[-1], clf.decision_function(X))
    np.testing.assert_array_equal(staged_proba[-1], clf.predict_proba(X))
    np.testing.assert_array_equal(staged_pred[-1], clf.predict(X))
    assert clf.decision_function(X).shape == (X.shape[0],)


def test_multiclass():
    X, y = load_iris(return_X_y=True)
    labels = np.array(["setosa", "versicolor", "virginica"])[y]
    clf = QNNBoostClassifier(weak_learner=_tree(2), n_estimators=15, random_state=0)
    clf.fit(X, labels)
    np.testing.assert_array_equal(clf.classes_, labels[[0, 50, 100]])
    assert all(len(stage) == 3 for stage in clf.estimators_)
    assert clf.estimator_weights_.shape == (15, 3)
    assert clf.init_raw_prediction_.shape == (3,)
    proba = clf.predict_proba(X)
    assert proba.shape == (150, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_allclose(clf.predict_log_proba(X), np.log(proba), atol=1e-10)
    assert clf.decision_function(X).shape == (150, 3)
    assert clf.score(X, labels) > 0.95
    assert set(clf.predict(X)) <= set(labels)


def test_feature_importances(regression_data):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = 3 * X[:, 0] + 0.5 * X[:, 3] + 0.1 * rng.normal(size=300)
    model = QNNBoostRegressor(
        weak_learner=_tree(2), n_estimators=40, max_features=1, random_state=0
    ).fit(X, y)
    imp = model.feature_importances_
    assert imp.shape == (5,)
    assert imp.sum() == pytest.approx(1.0)
    assert np.all(imp >= 0)
    assert np.argmax(imp) == 0
    multi = QNNBoostClassifier(weak_learner=_tree(2), n_estimators=5, random_state=0)
    assert multi.fit(*load_iris(return_X_y=True)).feature_importances_.sum() == pytest.approx(1.0)


def test_subsample_records_oob_improvement(regression_data):
    X, y = regression_data
    model = QNNBoostRegressor(
        weak_learner=_tree(), n_estimators=10, subsample=0.5, random_state=0
    ).fit(X, y)
    assert model.oob_improvement_.shape == (10,)
    assert model.oob_improvement_[0] > 0
    full = QNNBoostRegressor(weak_learner=_tree(), n_estimators=3).fit(X, y)
    assert full.oob_improvement_ is None


def test_reproducible_and_independent_of_n_jobs():
    X, y = load_iris(return_X_y=True)
    kwargs = {"weak_learner": _tree(2), "n_estimators": 6, "subsample": 0.8, "max_features": 2}
    a = QNNBoostClassifier(random_state=7, **kwargs).fit(X, y)
    b = QNNBoostClassifier(random_state=7, n_jobs=2, **kwargs).fit(X, y)
    np.testing.assert_array_equal(a.decision_function(X), b.decision_function(X))


@pytest.mark.parametrize(
    "learner",
    [Ridge(), DecisionTreeRegressor(max_depth=3, min_weight_fraction_leaf=0.01)],
    ids=["ridge", "tree_min_weight_fraction_leaf"],
)
def test_class_weight_check_without_tiny_weight_leaves(learner):
    # The check that expected_failed_checks excuses for tree learners holds for Ridge and for
    # trees that cannot grow leaves of down-weighted rows only.
    from sklearn.utils.estimator_checks import check_class_weight_classifiers

    model = QNNBoostClassifier(weak_learner=learner, n_estimators=25, random_state=0)
    check_class_weight_classifiers("QNNBoostClassifier", model)


@pytest.mark.parametrize("cls", [QNNBoostRegressor, QNNBoostClassifier])
def test_sample_weight_equivalence_with_tie_free_learner(cls):
    # The check that expected_failed_checks excuses for tree learners holds for Ridge.
    rng = np.random.RandomState(42)
    X = rng.rand(30, 3)
    y = rng.randint(0, 3, size=30)
    sw = rng.randint(0, 5, size=30)
    kwargs = {"weak_learner": Ridge(alpha=1.0), "n_estimators": 10, "random_state": 0}
    repeated = cls(**kwargs).fit(X.repeat(sw, axis=0), y.repeat(sw))
    Xw, yw, sww = shuffle(X, y, sw, random_state=0)
    weighted = cls(**kwargs).fit(Xw, yw, sample_weight=sww)
    method = "predict" if cls is QNNBoostRegressor else "predict_proba"
    np.testing.assert_allclose(
        getattr(weighted, method)(X), getattr(repeated, method)(X), rtol=1e-7, atol=1e-9
    )


def test_sample_weight_requires_supporting_learner(regression_data):
    X, y = regression_data

    class NoWeights(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            self.mean_ = float(np.mean(y))
            return self

        def predict(self, X):
            return np.full(X.shape[0], self.mean_)

    QNNBoostRegressor(weak_learner=NoWeights(), n_estimators=2).fit(X, y, np.full(200, 2.0))
    with pytest.raises(ValueError, match="sample_weight"):
        QNNBoostRegressor(weak_learner=NoWeights()).fit(X, y, np.arange(200.0))


@pytest.mark.parametrize(
    "method", ["predict", "predict_proba", "predict_log_proba", "decision_function"]
)
def test_unfitted_classifier_raises_not_fitted(method):
    with pytest.raises(NotFittedError):
        getattr(QNNBoostClassifier(weak_learner=_tree()), method)(np.zeros((2, 2)))


def test_expected_failed_checks():
    tree_booster = QNNBoostRegressor(weak_learner=_tree())
    assert "check_sample_weight_equivalence_on_dense_data" in expected_failed_checks(tree_booster)
    assert expected_failed_checks(QNNBoostRegressor(weak_learner=Ridge())) == {}
    assert expected_failed_checks(QNNBoostRegressor()) == {}
    tree_classifier = QNNBoostClassifier(weak_learner=_tree())
    assert set(expected_failed_checks(tree_classifier)) == {
        "check_sample_weight_equivalence_on_dense_data",
        "check_class_weight_classifiers",
    }
    assert expected_failed_checks(QNNBoostClassifier(weak_learner=Ridge())) == {}
    assert expected_failed_checks(QNNBoostClassifier()) == {}
    assert not hasattr(
        QNNBoostRegressor(weak_learner=_tree()).fit([[0.0], [1.0]], [0, 1]), "n_iter_"
    )


# ---------------------------------------------------------------- quantile and Poisson losses


def test_quantile_regressor_coverage():
    from qascade.losses import QuantileLoss

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(600, 2))
    y = X[:, 0] + rng.normal(size=600)
    for alpha in (0.2, 0.8):
        model = QNNBoostRegressor(
            loss=QuantileLoss(alpha=alpha), weak_learner=_tree(2), n_estimators=30, random_state=0
        ).fit(X, y)
        assert abs(np.mean(y < model.predict(X)) - alpha) < 0.07
    default = QNNBoostRegressor(loss="quantile", weak_learner=_tree(2), n_estimators=5)
    assert default.fit(X, y).loss_.alpha == 0.9


def test_poisson_regressor_predictions_positive_and_follow_sklearn():
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, size=(400, 2))
    y = rng.poisson(np.exp(0.5 + 2 * X[:, 0]))
    model = QNNBoostRegressor(
        loss="poisson", weak_learner=_tree(2), n_estimators=40, random_state=0
    ).fit(X, y)
    pred = model.predict(X)
    assert np.all(pred > 0)
    reference = HistGradientBoostingRegressor(loss="poisson", max_iter=40).fit(X, y).predict(X)
    assert np.corrcoef(pred, reference)[0, 1] > 0.9
    assert np.corrcoef(pred, X[:, 0])[0, 1] > 0.8
    staged = list(model.staged_predict(X))
    np.testing.assert_array_equal(staged[-1], pred)
    first_raw = model.init_raw_prediction_[0] + model.estimator_weights_[0, 0] * (
        model.estimators_[0][0].predict(X[:, model.estimator_features_[0][0]])
    )
    np.testing.assert_allclose(staged[0], np.exp(first_raw))
    assert model.train_score_[-1] < model.train_score_[0]


def test_poisson_regressor_rejects_invalid_targets():
    X = np.arange(10.0).reshape(-1, 1)
    model = QNNBoostRegressor(loss="poisson", weak_learner=_tree(1))
    with pytest.raises(ValueError, match="non-negative"):
        model.fit(X, np.arange(10.0) - 3)
    with pytest.raises(ValueError, match="positive"):
        model.fit(X, np.zeros(10))


def test_existing_losses_predict_unchanged(regression_data):
    X, y = regression_data
    for loss in ("squared_error", "absolute_error", "huber"):
        model = QNNBoostRegressor(loss=loss, weak_learner=_tree(2), n_estimators=5).fit(X, y)
        raw = model._raw_predict(X)[:, 0]
        np.testing.assert_array_equal(model.predict(X), raw)
        np.testing.assert_array_equal(list(model.staged_predict(X))[-1], raw)


# ---------------------------------------------------------------- class_weight


def _imbalanced():
    return make_classification(
        n_samples=300, n_features=5, n_informative=3, weights=[0.85], flip_y=0.05, random_state=2
    )


@pytest.mark.parametrize("early", [None, 3])
def test_balanced_class_weight_equals_sample_weight(early):
    from sklearn.utils.class_weight import compute_sample_weight

    X, y = _imbalanced()
    kw = {"weak_learner": _tree(2), "n_estimators": 8, "random_state": 0, "n_iter_no_change": early}
    a = QNNBoostClassifier(class_weight="balanced", **kw).fit(X, y)
    b = QNNBoostClassifier(**kw).fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    if early:
        np.testing.assert_array_equal(a.validation_score_, b.validation_score_)


def test_class_weight_dict_multiplies_sample_weight_and_multiclass():
    X, y = load_iris(return_X_y=True)
    sw = np.random.default_rng(0).uniform(0.5, 2, len(y))
    cw = {0: 1.0, 1: 2.0, 2: 0.5}
    kw = {"weak_learner": _tree(2), "n_estimators": 5, "random_state": 0}
    a = QNNBoostClassifier(class_weight=cw, **kw).fit(X, y, sample_weight=sw)
    b = QNNBoostClassifier(**kw).fit(X, y, sample_weight=sw * np.array([1.0, 2.0, 0.5])[y])
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


def test_class_weight_changes_predictions_default_unchanged():
    X, y = _imbalanced()
    kw = {"weak_learner": _tree(2), "n_estimators": 8, "random_state": 0}
    base = QNNBoostClassifier(**kw).fit(X, y)
    same = QNNBoostClassifier(class_weight=None, **kw).fit(X, y)
    np.testing.assert_array_equal(base.predict_proba(X), same.predict_proba(X))
    balanced = QNNBoostClassifier(class_weight="balanced", **kw).fit(X, y)
    assert balanced.predict(X).mean() > base.predict(X).mean()


def test_class_weight_invalid_and_clone_gridsearch():
    from sklearn.base import clone
    from sklearn.model_selection import GridSearchCV

    X, y = _imbalanced()
    with pytest.raises(ValueError, match="class_weight"):
        QNNBoostClassifier(class_weight="auto", weak_learner=_tree()).fit(X, y)
    est = QNNBoostClassifier(class_weight={0: 1, 1: 3}, weak_learner=_tree(1), n_estimators=3)
    assert clone(est).get_params()["class_weight"] == {0: 1, 1: 3}
    grid = GridSearchCV(est, {"class_weight": [None, "balanced"]}, cv=2).fit(X, y)
    assert grid.best_params_["class_weight"] in (None, "balanced")


# ---------------------------------------------------------------- user-supplied validation set


def test_validation_set_disables_internal_split(regression_data):
    X, y = regression_data
    X_tr, y_tr, X_va, y_va = X[:150], y[:150], X[150:], y[150:]
    kw = {"weak_learner": _tree(2), "n_estimators": 10, "n_iter_no_change": 20, "random_state": 0}
    model = QNNBoostRegressor(validation_fraction=0.5, **kw).fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
    other = QNNBoostRegressor(validation_fraction=0.1, **kw).fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
    np.testing.assert_array_equal(model.validation_score_, other.validation_score_)
    # trained on all of X_tr, like a fit without early stopping
    plain = QNNBoostRegressor(**{**kw, "n_iter_no_change": None}).fit(X_tr, y_tr)
    np.testing.assert_array_equal(model.predict(X_va), plain.predict(X_va))
    expected = [np.mean((y_va - p) ** 2) / 2 for p in model.staged_predict(X_va)]
    np.testing.assert_allclose(model.validation_score_, expected)


def test_validation_set_weights_and_classifier_labels(binary_data):
    from sklearn.metrics import log_loss

    X, y = binary_data
    kw = {"weak_learner": _tree(2), "n_estimators": 6, "n_iter_no_change": 10, "random_state": 0}
    sw_val = np.random.default_rng(0).uniform(0.5, 2, 50)
    clf = QNNBoostClassifier(**kw).fit(
        X[:150], y[:150], X_val=X[150:], y_val=y[150:], sample_weight_val=sw_val
    )
    proba = list(clf.staged_predict_proba(X[150:]))
    expected = [log_loss(y[150:], p, sample_weight=sw_val) for p in proba]
    np.testing.assert_allclose(clf.validation_score_, expected)
    with pytest.raises(ValueError, match="not among the classes"):
        QNNBoostClassifier(**kw).fit(X[:150], y[:150], X_val=X[150:], y_val=y[150:] + 5)


def test_validation_set_argument_errors(regression_data):
    X, y = regression_data
    kw = {"weak_learner": _tree(1), "n_estimators": 3, "random_state": 0}
    early = QNNBoostRegressor(n_iter_no_change=2, **kw)
    with pytest.raises(ValueError, match="y_val was not provided"):
        early.fit(X, y, X_val=X[:20])
    with pytest.raises(ValueError, match="X_val was not provided"):
        early.fit(X, y, y_val=y[:20])
    with pytest.raises(ValueError, match="without X_val"):
        early.fit(X, y, sample_weight_val=np.ones(20))
    with pytest.raises(ValueError, match="early stopping is off"):
        QNNBoostRegressor(**kw).fit(X, y, X_val=X[:20], y_val=y[:20])
    with pytest.raises(ValueError, match="features"):
        early.fit(X, y, X_val=X[:20, :2], y_val=y[:20])
    with pytest.raises(ValueError, match="inconsistent"):
        early.fit(X, y, X_val=X[:20], y_val=y[:19])
    with pytest.raises(ValueError, match="non-zero"):
        early.fit(X, y, X_val=X[:20], y_val=y[:20], sample_weight_val=np.zeros(20))


def test_validation_set_with_warm_start_and_monitor(regression_data):
    X, y = regression_data
    kw = {"weak_learner": _tree(2), "n_iter_no_change": 50, "random_state": 0, "warm_start": True}
    model = QNNBoostRegressor(n_estimators=4, **kw)
    model.fit(X[:100], y[:100], X_val=X[100:150], y_val=y[100:150])
    first = model.validation_score_.copy()
    seen = []
    model.set_params(n_estimators=8)
    model.fit(
        X[:100],
        y[:100],
        monitor=lambda i, m, info: seen.append(info["validation_loss"]),
        X_val=X[150:],
        y_val=y[150:],
    )
    assert len(seen) == 4
    assert all(v is not None for v in seen)
    assert model.validation_score_.shape == (8,)
    # earlier stages were rescored on the new validation set
    assert not np.allclose(model.validation_score_[:4], first)
    expected = [np.mean((y[150:] - p) ** 2) / 2 for p in model.staged_predict(X[150:])]
    np.testing.assert_allclose(model.validation_score_, expected)


def test_classifier_pickled_before_class_weight_loads_with_default():
    X, y = make_classification(40, random_state=0)
    model = QNNBoostClassifier(
        n_estimators=2, weak_learner=DecisionTreeRegressor(max_depth=1), random_state=0
    ).fit(X, y)
    state = model.__getstate__()
    del state["class_weight"]  # as saved before class_weight existed
    old = QNNBoostClassifier.__new__(QNNBoostClassifier)
    old.__setstate__(state)
    assert clone(old).get_params()["class_weight"] is None
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(old)).predict(X), model.predict(X))
