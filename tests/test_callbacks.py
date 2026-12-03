"""Tests of the monitor argument of fit, qascade.callbacks, resuming and logging."""

from __future__ import annotations

import logging
import os

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.tree import DecisionTreeRegressor

from qascade import QNNBoostClassifier, QNNBoostRegressor, QNNRegressor, load_model
from qascade.callbacks import Checkpoint
from qascade.serialization import save_model

INFO_KEYS = {
    "stage",
    "train_loss",
    "validation_loss",
    "oob_improvement",
    "n_circuit_executions",
    "elapsed_seconds",
}


@pytest.fixture(scope="module")
def data():
    return make_regression(n_samples=120, n_features=4, noise=5.0, random_state=0)


def _reg(n=6, **kwargs):
    kwargs.setdefault("weak_learner", DecisionTreeRegressor(max_depth=2))
    kwargs.setdefault("random_state", 0)
    return QNNBoostRegressor(n_estimators=n, **kwargs)


def _early(n):
    return _reg(n, subsample=0.8, n_iter_no_change=2, validation_fraction=0.25, tol=1.0)


def test_monitor_called_per_stage_with_info(data):
    X, y = data
    calls = []
    model = _reg(4, subsample=0.8)
    model.fit(X, y, monitor=lambda i, m, info: calls.append((i, m, dict(info))))
    assert [c[0] for c in calls] == [0, 1, 2, 3]
    assert all(c[1] is model for c in calls)
    for i, _, info in calls:
        assert set(info) == INFO_KEYS
        assert info["stage"] == i + 1
        assert info["validation_loss"] is None
        assert isinstance(info["oob_improvement"], float)
        assert info["elapsed_seconds"] >= 0
    np.testing.assert_array_equal([c[2]["train_loss"] for c in calls], model.train_score_)


def test_info_validation_loss_and_missing_oob(data):
    X, y = data
    infos = []
    model = _reg(5, n_iter_no_change=10, validation_fraction=0.2)
    model.fit(X, y, monitor=lambda i, m, info: infos.append(dict(info)))
    np.testing.assert_array_equal([d["validation_loss"] for d in infos], model.validation_score_)
    assert all(d["oob_improvement"] is None for d in infos)


def test_monitor_stops_and_keeps_stages(data):
    X, y = data
    model = _reg(10).fit(X, y, monitor=lambda i, m, info: i == 2)
    assert model.n_estimators_ == 3
    assert len(model.estimators_) == 3
    assert model.train_score_.shape == (3,)
    reference = _reg(3).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), reference.predict(X))


def test_state_inside_monitor_matches_a_shorter_fit(data):
    X, y = data
    seen = {}

    def monitor(i, model, info):
        seen[i + 1] = (
            model.predict(X),
            model.n_estimators_,
            model.train_score_.copy(),
            model.n_circuit_executions_,
            len(list(model.staged_predict(X))),
        )

    _reg(5, subsample=0.8).fit(X, y, monitor=monitor)
    for n, (pred, n_est, ts, executions, n_staged) in seen.items():
        short = _reg(n, subsample=0.8).fit(X, y)
        np.testing.assert_array_equal(pred, short.predict(X))
        assert n_est == n == n_staged
        np.testing.assert_array_equal(ts, short.train_score_)
        assert executions == short.n_circuit_executions_


def test_state_inside_monitor_with_usage_and_save(data, tmp_path):
    X, y = data[0][:30, :2], data[1][:30]
    learner = QNNRegressor(n_qubits=2, depth=1, max_iter=2, random_state=0)
    usages = []

    def monitor(i, model, info):
        usages.append(model.usage_.circuit_executions)
        assert model.n_circuit_executions_ == info["n_circuit_executions"]
        path = tmp_path / f"m{i}.qascade"
        save_model(model, path)
        assert load_model(path).n_estimators_ == i + 1

    model = QNNBoostRegressor(weak_learner=learner, n_estimators=2, random_state=0)
    model.fit(X, y, monitor=monitor)
    assert usages[0] < usages[1] == model.usage_.circuit_executions


def test_classifier_predict_proba_inside_monitor():
    X, y = make_classification(n_samples=80, n_features=4, random_state=0)
    probas = []
    learner = DecisionTreeRegressor(max_depth=2)
    model = QNNBoostClassifier(weak_learner=learner, n_estimators=3, random_state=0)
    model.fit(X, y, monitor=lambda i, m, info: probas.append(m.predict_proba(X)))
    short = QNNBoostClassifier(weak_learner=learner, n_estimators=2, random_state=0).fit(X, y)
    np.testing.assert_array_equal(probas[1], short.predict_proba(X))


def test_invalid_monitor(data):
    X, y = data
    with pytest.raises(TypeError, match="monitor"):
        _reg(2).fit(X, y, monitor="print")


def test_checkpoint_every_and_atomic(data, tmp_path):
    X, y = data
    path = tmp_path / "ck.qascade"
    checkpoint = Checkpoint(path, every=2)
    stages = []

    def monitor(i, model, info):
        checkpoint(i, model, info)
        stages.append(load_model(path).n_estimators_ if path.exists() else 0)

    _reg(5).fit(X, y, monitor=monitor)
    assert stages == [0, 2, 2, 4, 4]
    assert checkpoint.n_saved == 2
    assert os.listdir(tmp_path) == ["ck.qascade"]


def test_checkpoint_failure_keeps_old_file(data, tmp_path, monkeypatch):
    X, y = data
    path = tmp_path / "ck.qascade"
    checkpoint = Checkpoint(path)
    model = _reg(2).fit(X, y)
    checkpoint(0, model, {})
    before = path.read_bytes()

    def broken(model, tmp):
        with open(tmp, "wb") as f:
            f.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr("qascade.callbacks.save_model", broken)
    with pytest.raises(OSError, match="disk full"):
        checkpoint(1, model, {})
    assert path.read_bytes() == before
    assert os.listdir(tmp_path) == ["ck.qascade"]


def test_checkpoint_never_stops_and_validates(data, tmp_path):
    X, y = data
    model = _reg(3).fit(X, y, monitor=Checkpoint(tmp_path / "c"))
    assert model.n_estimators_ == 3
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="every"):
            Checkpoint(tmp_path / "c", every=bad)


def _stop_after(path, n):
    checkpoint = Checkpoint(path)

    def monitor(i, model, info):
        checkpoint(i, model, info)
        return i + 1 >= n

    return monitor


def _resume(make, X, y, tmp_path, stop_at=3, **fit_kwargs):
    full = make(6).fit(X, y, **fit_kwargs)
    path = tmp_path / "ck.qascade"
    make(6).fit(X, y, monitor=_stop_after(path, stop_at), **fit_kwargs)
    resumed = load_model(path)
    resumed.set_params(warm_start=True)
    assert resumed.n_estimators_ == stop_at
    resumed.fit(X, y, **fit_kwargs)
    return full, resumed


def _assert_same(full, resumed, X):
    assert resumed.n_estimators_ == full.n_estimators_
    np.testing.assert_array_equal(resumed.predict(X), full.predict(X))
    np.testing.assert_array_equal(resumed.train_score_, full.train_score_)
    assert resumed.n_circuit_executions_ == full.n_circuit_executions_
    np.testing.assert_array_equal(resumed.estimator_weights_, full.estimator_weights_)


def test_resume_equals_single_fit_with_subsample(data, tmp_path):
    X, y = data
    full, resumed = _resume(lambda n: _reg(n, subsample=0.8), X, y, tmp_path)
    _assert_same(full, resumed, X)
    np.testing.assert_array_equal(resumed.oob_improvement_, full.oob_improvement_)


def test_resume_with_sample_weight(data, tmp_path):
    X, y = data
    sw = np.linspace(0.5, 2.0, len(y))
    full, resumed = _resume(lambda n: _reg(n, subsample=0.7), X, y, tmp_path, sample_weight=sw)
    _assert_same(full, resumed, X)


@pytest.mark.parametrize("stop_at", [2, 3, 5])
def test_resume_equals_single_fit_with_early_stopping(data, tmp_path, stop_at):
    X, y = data
    full, resumed = _resume(_early, X, y, tmp_path, stop_at=stop_at)
    _assert_same(full, resumed, X)
    np.testing.assert_array_equal(resumed.validation_score_, full.validation_score_)


def test_resume_with_early_stopping_that_triggers(tmp_path):
    rng = np.random.RandomState(0)
    X = rng.normal(size=(100, 3))
    y = X[:, 0] + rng.normal(scale=2.0, size=100)

    def make(n):
        return _reg(n, n_iter_no_change=1, validation_fraction=0.3, learning_rate=1.0)

    full = make(12).fit(X, y)
    assert full.n_estimators_ < 12
    for stop_at in range(1, 5):
        path = tmp_path / f"ck{stop_at}.qascade"
        make(12).fit(X, y, monitor=_stop_after(path, stop_at))
        resumed = load_model(path).set_params(warm_start=True)
        resumed.fit(X, y)
        _assert_same(full, resumed, X)


def test_resume_corrective(data, tmp_path):
    X, y = data
    full, resumed = _resume(lambda n: _reg(n, corrective=True), X, y, tmp_path)
    np.testing.assert_allclose(resumed.predict(X), full.predict(X), rtol=1e-9)
    assert resumed.n_circuit_executions_ == full.n_circuit_executions_


def test_resume_quantum_learner(tmp_path):
    X, y = make_regression(n_samples=24, n_features=2, noise=1.0, random_state=0)

    def make(n):
        return QNNBoostRegressor(
            weak_learner=QNNRegressor(n_qubits=2, depth=1, max_iter=2),
            n_estimators=n,
            subsample=0.8,
            random_state=0,
        )

    full, resumed = _resume(make, X, y, tmp_path, stop_at=1)
    assert resumed.n_estimators_ == full.n_estimators_
    np.testing.assert_array_equal(resumed.predict(X), full.predict(X))
    np.testing.assert_array_equal(resumed.train_score_, full.train_score_)
    # The warm start re-evaluates the earlier circuits on the training rows; those executions
    # are spent inside fit (decision 42), so a resumed fit of circuit learners reports more.
    assert resumed.n_circuit_executions_ > full.n_circuit_executions_


def test_logging_records_always_and_verbose_prints_same(data, caplog, capsys):
    X, y = data
    with caplog.at_level(logging.INFO, logger="qascade.boosting"):
        _reg(3).fit(X, y)
    messages = [r.getMessage() for r in caplog.records if r.name == "qascade.boosting"]
    assert capsys.readouterr().out == ""
    assert messages[0] == "QNNBoostRegressor: fitting stages 1..3"
    assert len(messages) == 4
    assert all(r.levelno == logging.INFO for r in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="qascade.boosting"):
        _reg(3, verbose=1).fit(X, y)
    printed = capsys.readouterr().out.splitlines()
    logged = [r.getMessage() for r in caplog.records if r.name == "qascade.boosting"]
    assert printed == logged
    assert printed[1].startswith("stage    1  train loss ")


def test_logging_early_stop_message_matches_print(caplog, capsys):
    rng = np.random.RandomState(0)
    X, y = rng.normal(size=(60, 3)), rng.normal(size=60)
    model = _reg(30, n_iter_no_change=1, validation_fraction=0.3, learning_rate=1.0, verbose=1)
    with caplog.at_level(logging.INFO, logger="qascade.boosting"):
        model.fit(X, y)
    printed = capsys.readouterr().out.splitlines()
    assert any(m.startswith("Early stopping") for m in printed)
    assert printed == [r.getMessage() for r in caplog.records if r.name == "qascade.boosting"]


def test_null_handler_installed():
    handlers = logging.getLogger("qascade").handlers
    assert any(isinstance(h, logging.NullHandler) for h in handlers)


def test_booster_usage_is_not_shared_with_a_learner():
    X, y = make_regression(20, n_features=2, random_state=0)
    model = QNNBoostRegressor(
        n_estimators=1, weak_learner=QNNRegressor(n_qubits=2, max_iter=2), random_state=0
    ).fit(X, y / np.abs(y).max())
    learner = model.estimators_[0][0]
    assert model.usage_ is not learner.usage_
    before = model.usage_.circuit_executions
    learner.predict(X)
    assert model.usage_.circuit_executions == before
