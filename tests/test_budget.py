"""Tests of the hard circuit-execution budget: cost previews, learners and boosters."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from qiskit.circuit import ParameterVector, QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.datasets import make_classification, make_regression
from sklearn.tree import DecisionTreeRegressor

from qascade import QNNBoostClassifier, QNNBoostRegressor, QNNRegressor
from qascade.execution import PrimitiveEngine, ResourceUsage, StatevectorEngine

OPTIMIZERS = ["adam", "spsa", "sequential", "cobyla", "lbfgs"]


def _circuit():
    x = ParameterVector("x", 2)
    w = ParameterVector("w", 3)
    qc = QuantumCircuit(2)
    qc.ry(x[0], 0)
    qc.ry(x[1], 1)
    qc.rx(w[0], 0)
    qc.ry(w[1], 1)
    qc.cx(0, 1)
    qc.rz(w[2], 1)
    qc.rx(2 * w[0], 1)
    obs = SparsePauliOp.from_list([("ZZ", 1.0), ("XI", 0.5)])
    return qc, obs, (*x, *w)


def _engines():
    yield StatevectorEngine()
    yield PrimitiveEngine(StatevectorEstimator())
    try:
        from qiskit_aer.primitives import EstimatorV2 as AerEstimator
    except ImportError:  # pragma: no cover
        return
    yield PrimitiveEngine(AerEstimator(options={"backend_options": {"method": "statevector"}}))


@pytest.mark.parametrize("engine", list(_engines()), ids=lambda e: type(e).__name__)
def test_execution_cost_matches_usage(engine):
    qc, obs, params = _circuit()
    compiled = engine.compile(qc, obs, params)
    rng = np.random.default_rng(0)
    for n in (0, 1, 5):
        values = rng.uniform(-1, 1, (n, 5))
        before = compiled.usage.circuit_executions
        compiled.expectation(values)
        assert compiled.usage.circuit_executions - before == compiled.execution_cost(n)
        for wrt in ([2, 3, 4], [2], [0, 1, 2, 3, 4]):
            before = compiled.usage.circuit_executions
            compiled.value_and_gradient(values, wrt)
            assert compiled.usage.circuit_executions - before == compiled.execution_cost(
                n, gradient=True, wrt=wrt
            )
            before = compiled.usage.circuit_executions
            compiled.value_and_weighted_gradient(values, wrt, lambda out: np.ones_like(out))
            assert compiled.usage.circuit_executions - before == compiled.execution_cost(
                n, gradient=True, wrt=wrt
            )
    # Default wrt is every parameter.
    assert compiled.execution_cost(2, gradient=True) == compiled.execution_cost(
        2, gradient=True, wrt=range(5)
    )


# ---------------------------------------------------------------------------- learners


def _data(n=24):
    X, y = make_regression(n, n_features=2, noise=0.1, random_state=0)
    return X, y


def _learner(**kwargs):
    kwargs.setdefault("max_iter", 6)
    return QNNRegressor(n_qubits=2, random_state=0, **kwargs)


@pytest.mark.filterwarnings("ignore:COBYLA. Invalid MAXFUN:UserWarning")
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_learner_budget_is_hard(optimizer):
    X, y = _data()
    free = _learner(optimizer=optimizer).fit(X, y)
    assert free.budget_exhausted_ is False
    spent = free.usage_.circuit_executions
    n = len(X)
    for budget in (n, n + 1, spent // 3, spent // 2, spent - 1):
        limited = _learner(optimizer=optimizer, max_circuit_executions=budget).fit(X, y)
        assert limited.usage_.circuit_executions <= budget
        assert limited.budget_exhausted_ is True
        assert limited.n_iter_ == len(limited.loss_curve_)
        assert limited.n_iter_ <= free.n_iter_
        assert np.all(np.isfinite(limited.predict(X)))


@pytest.mark.filterwarnings("ignore:COBYLA. Invalid MAXFUN:UserWarning")
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_learner_large_budget_changes_nothing(optimizer):
    X, y = _data()
    free = _learner(optimizer=optimizer).fit(X, y)
    big = _learner(optimizer=optimizer, max_circuit_executions=free.usage_.circuit_executions).fit(
        X, y
    )
    assert big.budget_exhausted_ is False
    np.testing.assert_array_equal(big.weights_, free.weights_)
    assert big.loss_curve_ == free.loss_curve_
    assert big.readout_ == free.readout_
    assert big.n_iter_ == free.n_iter_


def test_learner_keeps_last_completed_iteration_or_initial_weights():
    X, y = _data()
    free = _learner(optimizer="adam").fit(X, y)
    n = len(X)
    # Only the readout fits: no iteration completes, the weights are the initial ones.
    none = _learner(optimizer="adam", max_circuit_executions=n).fit(X, y)
    assert none.n_iter_ == 0
    assert none.loss_curve_ == []
    start = _learner(optimizer="adam", max_iter=0).fit(X, y)
    np.testing.assert_array_equal(none.weights_, start.weights_)
    # Allow exactly two gradient evaluations: two iterations complete; the weights are the
    # iterate of the second one, as a free run with max_iter=2 produces them.
    compiled = free._compiled
    assert compiled is not None
    step = compiled.execution_cost(n, gradient=True, wrt=range(2, compiled.num_parameters))
    two = _learner(optimizer="adam", max_circuit_executions=n + 2 * step + step - 1).fit(X, y)
    assert two.n_iter_ == 2
    assert two.budget_exhausted_
    assert two.loss_curve_ == free.loss_curve_[:2]


def test_learner_budget_below_readout_raises():
    X, y = _data()
    with pytest.raises(ValueError, match="readout"):
        _learner(max_circuit_executions=len(X) - 1).fit(X, y)
    with pytest.raises(ValueError, match="readout"):
        _learner(optimizer="adam", max_iter=0, max_circuit_executions=3).fit(X, y)


def test_learner_param_clone_pickle_and_old_pickle():
    X, y = _data()
    model = _learner(max_circuit_executions=500)
    assert clone(model).get_params()["max_circuit_executions"] == 500
    fitted = model.fit(X, y)
    loaded = pickle.loads(pickle.dumps(fitted))
    assert loaded.max_circuit_executions == 500
    assert loaded.budget_exhausted_ == fitted.budget_exhausted_
    np.testing.assert_allclose(loaded.predict(X), fitted.predict(X))
    # A learner pickled before the parameter existed.
    state = fitted.__getstate__()
    del state["max_circuit_executions"]
    del state["budget_exhausted_"]
    old = QNNRegressor.__new__(QNNRegressor)
    old.__setstate__(state)
    assert old.max_circuit_executions is None
    assert old.budget_exhausted_ is False
    assert clone(old).get_params()["max_circuit_executions"] is None
    np.testing.assert_allclose(old.predict(X), fitted.predict(X))
    with pytest.raises(ValueError, match="max_circuit_executions"):
        QNNRegressor(max_circuit_executions=-1).fit(X, y)


# ---------------------------------------------------------------------------- boosters


def _budgets(total):
    return sorted({max(1, int(f * total)) for f in np.linspace(0.02, 1.3, 10)})


def _regressor(budget, **kwargs):
    kwargs.setdefault("weak_learner", QNNRegressor(n_qubits=2, max_iter=4))
    kwargs.setdefault("n_estimators", 4)
    return QNNBoostRegressor(max_circuit_executions=budget, random_state=0, **kwargs)


def _classifier(budget, **kwargs):
    kwargs.setdefault("weak_learner", QNNRegressor(n_qubits=2, max_iter=3))
    return QNNBoostClassifier(
        n_estimators=3, max_circuit_executions=budget, random_state=0, **kwargs
    )


def _class_data():
    return make_classification(
        40,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=0,
    )


@pytest.mark.parametrize(
    "extra",
    [{}, {"n_iter_no_change": 2}, {"subsample": 0.6}, {"n_iter_no_change": 2, "subsample": 0.7}],
    ids=["plain", "early", "subsample", "early-subsample"],
)
def test_regressor_budget_is_hard(extra):
    X, y = _data(30)
    total = _regressor(None, **extra).fit(X, y).n_circuit_executions_
    for budget in _budgets(total):
        model = _regressor(budget, **extra).fit(X, y)
        assert model.n_circuit_executions_ <= budget, budget
        assert model.usage_.circuit_executions >= 0
    unbounded = _regressor(10 * total, **extra).fit(X, y)
    reference = _regressor(None, **extra).fit(X, y)
    assert unbounded.n_circuit_executions_ == reference.n_circuit_executions_
    np.testing.assert_array_equal(unbounded.predict(X), reference.predict(X))


@pytest.mark.parametrize(
    "extra",
    [{}, {"n_iter_no_change": 2}, {"n_jobs": 2}, {"subsample": 0.6, "n_jobs": 2}],
    ids=["plain", "early", "jobs", "subsample-jobs"],
)
@pytest.mark.filterwarnings("ignore:max_circuit_executions=.*cannot pay:UserWarning")
def test_classifier_budget_is_hard(extra):
    X, y = _class_data()
    total = _classifier(None, **extra).fit(X, y).n_circuit_executions_
    for budget in _budgets(total):
        model = _classifier(budget, **extra).fit(X, y)
        assert model.n_circuit_executions_ <= budget, budget
    unbounded = _classifier(10 * total, **extra).fit(X, y)
    reference = _classifier(None, **extra).fit(X, y)
    assert unbounded.n_circuit_executions_ == reference.n_circuit_executions_
    np.testing.assert_array_equal(unbounded.predict_proba(X), reference.predict_proba(X))


def test_budget_actually_stops_inside_a_stage():
    X, y = _data(30)
    reference = _regressor(None, n_estimators=1).fit(X, y)
    one_stage = reference.n_circuit_executions_
    model = _regressor(one_stage - 1, n_estimators=1).fit(X, y)
    assert model.n_estimators_ == 1
    assert model.n_circuit_executions_ <= one_stage - 1
    assert model.estimators_[0][0].budget_exhausted_


def test_stage_not_started_when_minimum_is_unaffordable():
    X, y = _data(30)
    with pytest.warns(UserWarning, match="cannot pay for one stage"):
        model = _regressor(10).fit(X, y)
    assert model.n_estimators_ == 0
    assert model.n_circuit_executions_ == 0


def test_warm_start_respects_total_budget():
    X, y = _data(30)
    total = _regressor(None).fit(X, y).n_circuit_executions_
    first_budget = total // 2
    model = _regressor(first_budget, warm_start=True).fit(X, y)
    assert model.n_circuit_executions_ <= first_budget
    second_budget = (3 * total) // 4
    model.set_params(max_circuit_executions=second_budget)
    model.fit(X, y)
    assert model.n_circuit_executions_ <= second_budget
    model.set_params(max_circuit_executions=2 * total)
    model.fit(X, y)
    assert model.n_circuit_executions_ <= 2 * total


def test_weak_learner_own_budget_is_respected():
    X, y = _data(30)
    own = len(X) + 40
    model = _regressor(
        10**6,
        n_estimators=2,
        weak_learner=QNNRegressor(n_qubits=2, max_iter=4, max_circuit_executions=own),
    ).fit(X, y)
    for stage in model.estimators_:
        for learner in stage:
            assert learner.usage_.circuit_executions - len(X) <= own  # predictions on X come on top
            assert learner.max_circuit_executions == own


class _CostlyTree(RegressorMixin, BaseEstimator):
    """A third-party learner: no budget parameter, reports a fixed cost per fit."""

    def __init__(self, cost=100):
        self.cost = cost

    def fit(self, X, y, sample_weight=None):
        self.tree_ = DecisionTreeRegressor(max_depth=2).fit(X, y, sample_weight=sample_weight)
        self.usage_ = ResourceUsage(expectation_evaluations=1, circuit_executions=self.cost)
        return self

    def predict(self, X):
        return self.tree_.predict(X)


def test_third_party_learner_is_only_checked_between_stages():
    X, y = _data(30)
    model = QNNBoostRegressor(
        weak_learner=_CostlyTree(cost=100),
        n_estimators=10,
        max_circuit_executions=250,
        random_state=0,
    ).fit(X, y)
    # Stages cost 100 each: checked before each stage, so the third one starts at 200 < 250.
    assert model.n_estimators_ == 3
    assert model.n_circuit_executions_ == 300
