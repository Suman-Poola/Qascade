"""scikit-learn API conformance of the boosted estimators (with a classical weak learner)."""

from __future__ import annotations

from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.estimator_checks import parametrize_with_checks

from qascade.boosting import BoostedQCNNClassifier, BoostedQCNNRegressor, expected_failed_checks

ESTIMATORS = [
    BoostedQCNNRegressor(
        weak_learner=DecisionTreeRegressor(max_depth=3), n_estimators=25, random_state=0
    ),
    BoostedQCNNClassifier(
        weak_learner=DecisionTreeRegressor(max_depth=3), n_estimators=25, random_state=0
    ),
]


@parametrize_with_checks(ESTIMATORS, expected_failed_checks=expected_failed_checks)
def test_sklearn_compatible_estimator(estimator, check):
    check(estimator)
