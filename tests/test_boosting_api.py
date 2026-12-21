"""Tests for the booster and learner parameter API of decision 39.

The boosters keep only boosting parameters; learner settings go to ``weak_learner``. The old
booster parameters and ``QNNRegressor(learning_rate=...)`` still work with a ``FutureWarning``.
"""

from __future__ import annotations

import pickle
import warnings
from typing import Any

import numpy as np
import pytest
from qiskit.circuit import ParameterVector, QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils._param_validation import InvalidParameterError

from qascade.boosting import QNNBoostClassifier, QNNBoostRegressor
from qascade.exceptions import QascadeError
from qascade.learners import CircuitRegressor, QNNRegressor
from qascade.optimizers import SPSA


def _of(category: type[Warning], record: Any) -> list[Any]:
    """The warnings of ``category`` in ``record``.

    Dependencies add warnings of their own (SciPy 2.0 deprecates the ``csr_matrix`` that Qiskit
    builds), so the tests look only at the category that Qascade raises.
    """
    return [w for w in record if issubclass(w.category, category)]


def _error_on_qascade_warnings() -> None:
    """Inside ``warnings.catch_warnings()``: turn warnings into errors, except a dependency's
    ``DeprecationWarning`` raised from its own code. Qascade's deprecations are FutureWarnings."""
    warnings.simplefilter("error")
    warnings.filterwarnings("ignore", category=DeprecationWarning, module="(?!qascade)")


@pytest.fixture(scope="module")
def data() -> tuple[Any, Any, Any, Any]:
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(24, 3))
    y = np.sin(2 * X[:, 0]) + X[:, 1]
    y_bin = (X[:, 0] + X[:, 1] > 0).astype(int)
    y_tri = np.digitize(X[:, 0], [-0.3, 0.3])
    return X, y, y_bin, y_tri


# --------------------------------------------------------------------------------------------
# deprecated booster parameters
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("target", [1, 2, 3], ids=["regression", "binary", "multiclass"])
def test_deprecated_booster_parameters_warn_and_match_weak_learner(data, target):
    X = data[0]
    y = data[target]
    cls = QNNBoostRegressor if target == 1 else QNNBoostClassifier
    new = cls(
        weak_learner=QNNRegressor(n_qubits=2, max_iter=3), n_estimators=3, random_state=0
    ).fit(X, y)
    with pytest.warns(FutureWarning) as record:
        old = cls(n_qubits=2, max_iter=3, n_estimators=3, random_state=0).fit(X, y)
    record = _of(FutureWarning, record)
    assert len(record) == 1
    text = str(record[0].message)
    assert "n_qubits, max_iter" in text
    assert "deprecated in qascade 0.5" in text
    assert "removed in 1.0" in text
    assert "weak_learner=QNNRegressor(n_qubits=2, max_iter=3)" in text
    assert record[0].filename == __file__
    predict = "predict" if target == 1 else "decision_function"
    np.testing.assert_array_equal(getattr(old, predict)(X), getattr(new, predict)(X))


def test_single_deprecated_parameter_is_singular(data):
    with pytest.warns(FutureWarning, match=r"The parameter max_iter of QNNBoostRegressor was"):
        QNNBoostRegressor(max_iter=2, n_estimators=1, random_state=0).fit(data[0], data[1])


def test_default_booster_equals_default_learner(data):
    X, y = data[0], data[1]
    with warnings.catch_warnings():
        _error_on_qascade_warnings()
        default = QNNBoostRegressor(n_estimators=2, random_state=0).fit(X, y)
        explicit = QNNBoostRegressor(
            weak_learner=QNNRegressor(), n_estimators=2, random_state=0
        ).fit(X, y)
    np.testing.assert_array_equal(default.predict(X), explicit.predict(X))
    assert isinstance(default.estimators_[0][0], QNNRegressor)


def test_deprecated_parameters_with_weak_learner_raise(data):
    model = QNNBoostRegressor(weak_learner=QNNRegressor(n_qubits=2), n_qubits=2, max_iter=1)
    with pytest.raises(ValueError, match=r"n_qubits, max_iter.*cannot be combined"):
        model.fit(data[0], data[1])
    with pytest.raises(ValueError, match="cannot be combined with weak_learner"):
        QNNBoostClassifier(weak_learner=DecisionTreeRegressor(), precision=None).fit(
            data[0], data[2]
        )


def test_deprecated_parameters_keep_their_validation():
    X = np.zeros((4, 2))
    for kwargs in ({"n_qubits": 1}, {"conv_reps": 0}, {"max_iter": -1}):
        with pytest.raises(InvalidParameterError):
            QNNBoostRegressor(**kwargs).fit(X, np.arange(4.0))


def test_deprecated_parameters_survive_get_params_and_clone():
    from sklearn.base import clone

    model = QNNBoostRegressor(n_qubits=3)
    assert model.get_params()["max_iter"] == "deprecated"
    assert clone(model).n_qubits == 3
    assert clone(model).max_iter == "deprecated"


# --------------------------------------------------------------------------------------------
# learning_rate -> learning_rate_init
# --------------------------------------------------------------------------------------------


def _circuit_regressor(**kwargs: Any) -> CircuitRegressor:
    x, w = ParameterVector("x", 1), ParameterVector("w", 2)
    circuit = QuantumCircuit(1)
    circuit.ry(x[0], 0)
    circuit.ry(w[0], 0)
    circuit.rz(w[1], 0)
    return CircuitRegressor(circuit, x, w, **kwargs)


def _learner_cases() -> list[Any]:
    return [
        pytest.param(lambda **kw: QNNRegressor(n_qubits=2, **kw), id="QNNRegressor"),
        pytest.param(_circuit_regressor, id="CircuitRegressor"),
    ]


@pytest.mark.parametrize("make", _learner_cases())
def test_learning_rate_alias_warns_and_matches(make):
    X = np.linspace(-1, 1, 12).reshape(-1, 1)
    y = np.sin(X[:, 0])
    new = make(max_iter=3, learning_rate_init=0.3, random_state=0).fit(X, y)
    with pytest.warns(FutureWarning, match="learning_rate of .* was deprecated") as record:
        old = make(max_iter=3, learning_rate=0.3, random_state=0).fit(X, y)
    record = _of(FutureWarning, record)
    assert "learning_rate_init=0.3" in str(record[0].message)
    assert record[0].filename == __file__
    np.testing.assert_array_equal(old.weights_, new.weights_)
    np.testing.assert_array_equal(old.predict(X), new.predict(X))


@pytest.mark.parametrize("make", _learner_cases())
def test_learning_rate_and_learning_rate_init_together_raise(make):
    X = np.linspace(-1, 1, 6).reshape(-1, 1)
    with pytest.raises(ValueError, match="learning_rate and learning_rate_init are both set"):
        make(max_iter=1, learning_rate=0.1, learning_rate_init=0.1).fit(X, X[:, 0])


def test_learning_rate_init_default_is_the_adam_default():
    X = np.linspace(-1, 1, 12).reshape(-1, 1)
    y = np.sin(X[:, 0])
    default = QNNRegressor(n_qubits=2, max_iter=3, random_state=0).fit(X, y)
    explicit = QNNRegressor(n_qubits=2, max_iter=3, learning_rate_init=0.1, random_state=0).fit(
        X, y
    )
    np.testing.assert_array_equal(default.weights_, explicit.weights_)


@pytest.mark.parametrize("optimizer", ["spsa", "cobyla", SPSA(max_iter=2)], ids=str)
def test_learning_rate_init_with_other_optimizer_warns(optimizer):
    X = np.linspace(-1, 1, 8).reshape(-1, 1)
    model = QNNRegressor(n_qubits=2, max_iter=8, optimizer=optimizer, learning_rate_init=0.2)
    with pytest.warns(UserWarning, match=r"learning_rate_init=0\.2 is ignored.*not 'adam'") as w:
        model.fit(X, X[:, 0])
    assert _of(UserWarning, w)[0].filename == __file__


@pytest.mark.parametrize("optimizer", ["spsa", "adam", "Adam "])
def test_no_warning_without_learning_rate_init_or_with_adam(optimizer):
    X = np.linspace(-1, 1, 8).reshape(-1, 1)
    kwargs = {"learning_rate_init": 0.2} if optimizer.strip().lower() == "adam" else {}
    with warnings.catch_warnings():
        _error_on_qascade_warnings()
        QNNRegressor(n_qubits=2, max_iter=2, optimizer=optimizer, **kwargs).fit(X, X[:, 0])


def test_models_saved_by_rc1_gain_learning_rate_init():
    X = np.linspace(-1, 1, 8).reshape(-1, 1)
    model = QNNRegressor(n_qubits=2, max_iter=2, random_state=0).fit(X, X[:, 0])
    state = model.__getstate__()
    del state["learning_rate_init"]
    state["learning_rate"] = 0.25  # what 0.1.0rc1 stored
    restored = QNNRegressor.__new__(QNNRegressor)
    restored.__setstate__(state)
    assert restored.learning_rate_init == 0.25
    assert restored.learning_rate == "deprecated"
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    assert restored.get_params()["learning_rate_init"] == 0.25


# --------------------------------------------------------------------------------------------
# attach and GridSearchCV
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("make", [QNNBoostRegressor, QNNBoostClassifier])
def test_booster_attach_after_pickling(data, make):
    X = data[0]
    y = data[1] if make is QNNBoostRegressor else data[2]
    model = make(weak_learner=QNNRegressor(n_qubits=2, max_iter=2), n_estimators=2, random_state=0)
    model.fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.attach() is restored
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))


def test_booster_attach_reattaches_a_primitive(data):
    X, y = data[0], data[1]
    learner = QNNRegressor(n_qubits=2, max_iter=2, estimator=StatevectorEstimator())
    model = QNNBoostRegressor(weak_learner=learner, n_estimators=2, random_state=0).fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    with pytest.raises(QascadeError, match="attach"):
        restored.predict(X)
    estimator = StatevectorEstimator()
    assert restored.attach(estimator=estimator) is restored
    assert all(lr.estimator is estimator for stage in restored.estimators_ for lr in stage)
    np.testing.assert_allclose(restored.predict(X), model.predict(X), atol=1e-12)


def test_booster_attach_reattaches_the_weak_learner_for_warm_start(data):
    X, y = data[0], data[1]
    learner = QNNRegressor(
        n_qubits=2, max_iter=1, estimator=StatevectorEstimator(seed=0), precision=0.05
    )
    model = QNNBoostRegressor(weak_learner=learner, n_estimators=1, random_state=0).fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    estimator = StatevectorEstimator(seed=0)
    restored.attach(estimator=estimator)
    assert restored.weak_learner.estimator is estimator
    restored.set_params(warm_start=True, n_estimators=2).fit(X, y)
    assert restored.n_estimators_ == 2


def test_booster_attach_unfitted_raises():
    for model in (QNNBoostRegressor(), QNNBoostClassifier()):
        with pytest.raises(NotFittedError):
            model.attach()


def test_booster_attach_leaves_classical_learners_alone(data):
    model = QNNBoostRegressor(weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=3)
    model.fit(data[0], data[1])
    before = model.predict(data[0])
    assert model.attach(estimator=object()) is model
    np.testing.assert_array_equal(model.predict(data[0]), before)


def test_grid_search_reaches_learner_parameters(data):
    X, y = data[0][:16], data[1][:16]
    search = GridSearchCV(
        QNNBoostRegressor(weak_learner=QNNRegressor(max_iter=2), n_estimators=2, random_state=0),
        {"weak_learner__n_qubits": [2, 3]},
        cv=2,
    ).fit(X, y)
    assert set(search.cv_results_["param_weak_learner__n_qubits"]) == {2, 3}
    assert search.best_params_["weak_learner__n_qubits"] in (2, 3)
    assert (
        search.best_estimator_.estimators_[0][0].n_qubits
        == search.best_params_["weak_learner__n_qubits"]
    )
