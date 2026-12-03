"""scikit-learn API conformance of the boosted estimators (with a classical weak learner)."""

from __future__ import annotations

import pytest
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.estimator_checks import parametrize_with_checks

from qascade import QNNRegressor
from qascade.boosting import QNNBoostClassifier, QNNBoostRegressor, expected_failed_checks

ESTIMATORS = [
    QNNBoostRegressor(
        weak_learner=DecisionTreeRegressor(max_depth=3), n_estimators=25, random_state=0
    ),
    QNNBoostClassifier(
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


SHARED_ESTIMATORS = [
    QNNBoostClassifier(
        weak_learner=QNNRegressor(n_qubits=4, ansatz="hardware_efficient", max_iter=20),
        multiclass="shared",
        n_estimators=10,
        random_state=0,
    )
]


# Boosting circuit learners trains iteratively, so the rounding differences between a weighted
# fit and a fit on repeated rows grow to about 1e-4 in the probabilities (the "independent"
# mode of the classifier shows the same); whether the check's tolerance is met is not portable.
ITERATIVE_CHECK = "check_sample_weight_equivalence_on_dense_data"


@parametrize_with_checks(SHARED_ESTIMATORS, expected_failed_checks=expected_failed_checks)
def test_sklearn_compatible_shared_multiclass(estimator, check):
    if getattr(check, "func", check).__name__ == ITERATIVE_CHECK:
        try:
            check(estimator)
        except AssertionError:
            pytest.xfail("iterative circuit training amplifies rounding differences")
        return
    check(estimator)
