"""scikit-learn API conformance of the boosted estimators (with a classical weak learner)."""

from __future__ import annotations

import pytest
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

# Fails or passes depending on the platform's floating-point rounding (see
# expected_failed_checks), so it cannot be a strict xfail like the other excused checks.
PLATFORM_DEPENDENT_CHECK = "check_sample_weight_equivalence_on_dense_data"


def _strict_expected_failed_checks(estimator):
    failed = expected_failed_checks(estimator)
    failed.pop(PLATFORM_DEPENDENT_CHECK, None)
    return failed


@parametrize_with_checks(ESTIMATORS, expected_failed_checks=_strict_expected_failed_checks)
def test_sklearn_compatible_estimator(estimator, check):
    reason = expected_failed_checks(estimator).get(PLATFORM_DEPENDENT_CHECK)
    if reason is not None and getattr(check, "func", check).__name__ == PLATFORM_DEPENDENT_CHECK:
        try:
            check(estimator)
        except AssertionError:
            pytest.xfail(reason)
        return
    check(estimator)
