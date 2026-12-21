"""Tests for the booster and learner parameter API of decision 39.

The boosters keep only boosting parameters; learner settings go to ``weak_learner``. The old
booster parameters and ``QNNRegressor(learning_rate=...)``, deprecated in 0.5, were removed in
1.0: passing them raises ``TypeError``, and models saved with them still load.
"""

from __future__ import annotations

import pickle
import warnings
from typing import Any

import numpy as np
import pytest
from qiskit.circuit import ParameterVector, QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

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
# booster parameters removed in 1.0
# --------------------------------------------------------------------------------------------

#: The learner parameters the boosters took before 1.0, with their 0.1.0rc1 defaults.
REMOVED_BOOSTER_PARAMS = {
    "n_qubits": 4,
    "depth": None,
    "conv_reps": 1,
    "share_weights": True,
    "feature_map": "angle",
    "ansatz": "qcnn",
    "optimizer": "adam",
    "max_iter": 50,
    "estimator": None,
    "pass_manager": None,
    "precision": None,
}


@pytest.mark.parametrize("cls", [QNNBoostRegressor, QNNBoostClassifier])
@pytest.mark.parametrize("name", list(REMOVED_BOOSTER_PARAMS))
def test_removed_booster_parameters_raise_type_error(cls, name):
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
        cls(**{name: REMOVED_BOOSTER_PARAMS[name]})


@pytest.mark.parametrize("cls", [QNNBoostRegressor, QNNBoostClassifier])
def test_removed_booster_parameters_are_not_parameters(cls):
    assert not set(REMOVED_BOOSTER_PARAMS) & set(cls().get_params(deep=False))
    with pytest.raises(ValueError, match="Invalid parameter 'max_iter'"):
        cls().set_params(max_iter=3)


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


def _old_booster_state(model: Any, removed: dict[str, Any]) -> dict[str, Any]:
    """The pickled state of ``model`` as a booster saved before 1.0 with ``removed`` stored."""
    state = model.__getstate__()
    state.update(removed)
    return state


def _restore(cls: type, state: dict[str, Any]) -> Any:
    restored = cls.__new__(cls)
    restored.__setstate__(state)
    return restored


@pytest.mark.parametrize(
    "removed",
    [REMOVED_BOOSTER_PARAMS, dict.fromkeys(REMOVED_BOOSTER_PARAMS, "deprecated")],
    ids=["0.1.0rc1", "0.5"],
)
@pytest.mark.parametrize("target", [1, 2], ids=["regressor", "classifier"])
def test_old_boosters_with_unset_learner_parameters_load(data, removed, target):
    X, y = data[0], data[target]
    cls = QNNBoostRegressor if target == 1 else QNNBoostClassifier
    model = cls(weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=3, random_state=0)
    model.fit(X, y)
    state = _old_booster_state(model, removed)
    state["weak_learner"] = None  # what a booster with the default learner stored
    restored = _restore(cls, state)
    assert not set(REMOVED_BOOSTER_PARAMS) & set(vars(restored))
    assert restored.get_params(deep=False) == {**model.get_params(deep=False), "weak_learner": None}
    assert clone(restored).weak_learner is None
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))


def test_old_booster_learner_settings_become_the_weak_learner(data):
    X, y = data[0], data[1]
    learner = QNNRegressor(n_qubits=2, max_iter=1)
    model = QNNBoostRegressor(weak_learner=learner, n_estimators=1, random_state=0).fit(X, y)
    state = _old_booster_state(model, {**REMOVED_BOOSTER_PARAMS, "n_qubits": 2, "max_iter": 1})
    state["weak_learner"] = None  # 0.1.0rc1 and 0.5 built the learner from n_qubits, max_iter
    restored = _restore(QNNBoostRegressor, state)
    assert not set(REMOVED_BOOSTER_PARAMS) & set(vars(restored))
    assert isinstance(restored.weak_learner, QNNRegressor)
    assert restored.weak_learner.get_params() == learner.get_params()
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    # A warm-start continuation adds stages of the same learner, as before.
    restored.set_params(warm_start=True, n_estimators=2).fit(X, y)
    longer = QNNBoostRegressor(weak_learner=learner, n_estimators=2, random_state=0).fit(X, y)
    np.testing.assert_array_equal(restored.predict(X), longer.predict(X))


def test_old_booster_settings_next_to_a_weak_learner_are_dropped(data):
    X, y = data[0], data[1]
    tree = DecisionTreeRegressor(max_depth=2)
    model = QNNBoostRegressor(weak_learner=tree, n_estimators=2, random_state=0).fit(X, y)
    # 0.1.0rc1 ignored these next to weak_learner; 0.5 refused to fit with them.
    restored = _restore(QNNBoostRegressor, _old_booster_state(model, {"n_qubits": 2}))
    assert "n_qubits" not in vars(restored)
    assert restored.weak_learner.get_params() == tree.get_params()
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))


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
def test_learning_rate_is_removed_from_learners(make):
    with pytest.raises(TypeError, match="unexpected keyword argument 'learning_rate'"):
        make(learning_rate=0.3)
    assert "learning_rate" not in make().get_params()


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


@pytest.mark.parametrize(
    ("stored", "learning_rate_init"),
    [
        ({"learning_rate": 0.25}, 0.25),  # 0.1.0rc1: learning_rate, default 0.1
        ({"learning_rate": 0.1}, None),
        ({"learning_rate_init": None, "learning_rate": 0.25}, 0.25),  # 0.5: the alias was set
        ({"learning_rate_init": 0.3, "learning_rate": "deprecated"}, 0.3),
        ({"learning_rate_init": None, "learning_rate": "deprecated"}, None),
    ],
)
def test_models_saved_with_learning_rate_gain_learning_rate_init(stored, learning_rate_init):
    X = np.linspace(-1, 1, 8).reshape(-1, 1)
    model = QNNRegressor(n_qubits=2, max_iter=2, random_state=0).fit(X, X[:, 0])
    state = model.__getstate__()
    del state["learning_rate_init"]
    state.update(stored)
    restored = QNNRegressor.__new__(QNNRegressor)
    restored.__setstate__(state)
    assert restored.learning_rate_init == learning_rate_init
    assert "learning_rate" not in vars(restored)
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    assert restored.get_params()["learning_rate_init"] == learning_rate_init
    assert clone(restored).learning_rate_init == learning_rate_init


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
