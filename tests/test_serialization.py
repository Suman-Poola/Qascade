"""Tests for qascade.serialization."""

from __future__ import annotations

import json
import threading
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.tree import DecisionTreeRegressor

import qascade.serialization as ser
from qascade.boosting import QNNBoostClassifier, QNNBoostRegressor
from qascade.exceptions import QascadeError
from qascade.serialization import FORMAT_VERSION, load_model, save_model


@pytest.fixture(scope="module")
def data() -> tuple[Any, Any, Any]:
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(60, 3))
    y = np.sin(3 * X[:, 0]) + X[:, 1]
    return X, y, (y > np.median(y)).astype(int)


def _regressor(data: Any) -> QNNBoostRegressor:
    X, y, _ = data
    return QNNBoostRegressor(
        weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=5, random_state=0
    ).fit(X, y)


def test_regressor_roundtrip(tmp_path: Path, data: Any) -> None:
    model = _regressor(data)
    path = tmp_path / "m.qascade"
    save_model(model, path)
    loaded = load_model(path)
    assert isinstance(loaded, QNNBoostRegressor)
    np.testing.assert_array_equal(loaded.predict(data[0]), model.predict(data[0]))


def test_classifier_roundtrip_via_method(tmp_path: Path, data: Any) -> None:
    X, _, c = data
    model = QNNBoostClassifier(
        weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=5, random_state=0
    ).fit(X, c)
    path = tmp_path / "c.zip"
    model.save(path)
    loaded = load_model(str(path))
    np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))
    np.testing.assert_array_equal(loaded.classes_, model.classes_)


def test_manifest(tmp_path: Path, data: Any) -> None:
    path = tmp_path / "m.zip"
    save_model(_regressor(data), path)
    with zipfile.ZipFile(path) as z:
        assert set(z.namelist()) == {"manifest.json", "model.joblib"}
        manifest = json.loads(z.read("manifest.json"))
    assert manifest["format_version"] == FORMAT_VERSION
    assert manifest["class"] == "qascade.boosting.QNNBoostRegressor"
    assert set(manifest["versions"]) == {"qascade", "qiskit", "scikit-learn", "numpy", "python"}
    assert manifest["versions"]["qascade"] == ser.__version__
    assert manifest["params"]["n_estimators"] == 5
    assert "DecisionTreeRegressor" in manifest["params"]["weak_learner"]
    assert manifest["params"]["estimator"] == "deprecated"


def test_not_a_zip(tmp_path: Path) -> None:
    path = tmp_path / "x"
    path.write_text("hello")
    with pytest.raises(QascadeError, match="not a zip"):
        load_model(path)


@pytest.mark.parametrize("missing", ["manifest.json", "model.joblib"])
def test_missing_member(tmp_path: Path, data: Any, missing: str) -> None:
    good = tmp_path / "g.zip"
    save_model(_regressor(data), good)
    bad = tmp_path / "b.zip"
    with zipfile.ZipFile(good) as src, zipfile.ZipFile(bad, "w") as dst:
        for name in src.namelist():
            if name != missing:
                dst.writestr(name, src.read(name))
    with pytest.raises(QascadeError, match=missing):
        load_model(bad)


def _rewrite_manifest(src: Path, dst: Path, edit: Any) -> None:
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for name in zin.namelist():
            raw = zin.read(name)
            if name == "manifest.json":
                raw = edit(raw)
            zout.writestr(name, raw)


@pytest.mark.parametrize("version", [FORMAT_VERSION + 1, 0, "x"])
def test_bad_format_version(tmp_path: Path, data: Any, version: Any) -> None:
    good = tmp_path / "g.zip"
    save_model(_regressor(data), good)
    bad = tmp_path / "b.zip"

    def edit(raw: bytes) -> bytes:
        m = json.loads(raw)
        m["format_version"] = version
        return json.dumps(m).encode()

    _rewrite_manifest(good, bad, edit)
    with pytest.raises(QascadeError, match="format version"):
        load_model(bad)


@pytest.mark.parametrize("raw", [b"not json", b"[]", b"{}"])
def test_unreadable_manifest(tmp_path: Path, data: Any, raw: bytes) -> None:
    good = tmp_path / "g.zip"
    save_model(_regressor(data), good)
    bad = tmp_path / "b.zip"
    _rewrite_manifest(good, bad, lambda _: raw)
    with pytest.raises(QascadeError, match="manifest"):
        load_model(bad)


def test_version_mismatch_warns(tmp_path: Path, data: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "m.zip"
    save_model(_regressor(data), path)
    monkeypatch.setattr(ser, "__version__", "99.1.0")
    with pytest.warns(UserWarning, match="written by Qascade"):
        load_model(path)


def test_patch_difference_does_not_warn(
    tmp_path: Path, data: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "m.zip"
    monkeypatch.setattr(ser, "__version__", "1.2.3")
    save_model(_regressor(data), path)
    monkeypatch.setattr(ser, "__version__", "1.2.9")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_model(path)


class _Dummy(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    def __init__(self, estimator: Any = None, pass_manager: Any = None) -> None:
        self.estimator = estimator
        self.pass_manager = pass_manager

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _Dummy:
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X: Any) -> Any:
        return np.full(len(X), self.mean_)

    def attach(self, estimator: Any = None, pass_manager: Any = None) -> None:
        self.estimator = estimator
        self.pass_manager = pass_manager

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["estimator"] = None
        state["pass_manager"] = None
        return state


class _Unpicklable:
    def __init__(self) -> None:
        self.lock = threading.Lock()

    def __repr__(self) -> str:
        return "<unpicklable>"


def test_reattach_to_booster_and_learners(tmp_path: Path, data: Any) -> None:
    X, y, _ = data
    model = QNNBoostRegressor(weak_learner=_Dummy(), n_estimators=3, random_state=0).fit(X, y)
    path = tmp_path / "m.zip"
    save_model(model, path)
    eng, pm = object(), object()
    plain = load_model(path)
    assert all(lr.estimator is None for stage in plain.estimators_ for lr in stage)
    loaded = load_model(path, estimator=eng, pass_manager=pm)
    # The booster's deprecated backend parameters stay unset; only its learners are attached.
    assert loaded.estimator == "deprecated"
    assert loaded.pass_manager == "deprecated"
    for stage in loaded.estimators_:
        for learner in stage:
            assert learner.estimator is eng
            assert learner.pass_manager is pm


def test_bare_learner_roundtrip(tmp_path: Path) -> None:
    learner = _Dummy(estimator=_Unpicklable()).fit(np.zeros((3, 1)), [1.0, 2.0, 3.0])
    path = tmp_path / "l.zip"
    save_model(learner, path)
    eng = object()
    loaded = load_model(path, estimator=eng)
    assert loaded.estimator is eng
    assert loaded.mean_ == 2.0


def test_unpicklable_booster_backend_is_not_written(tmp_path: Path, data: Any) -> None:
    X, _, _ = data
    model = _regressor(data)
    backend = _Unpicklable()
    # Boosters written by 0.1.0rc1 (and the deprecated parameters) still hold a backend.
    model.set_params(estimator=backend, pass_manager=_Unpicklable())
    path = tmp_path / "m.zip"
    save_model(model, path)
    assert model.estimator is backend  # the original is untouched
    with zipfile.ZipFile(path) as z:
        assert json.loads(z.read("manifest.json"))["params"]["estimator"] == "<unpicklable>"
    loaded = load_model(path)
    assert loaded.estimator is None
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


def test_object_without_get_params_and_nan_param(tmp_path: Path) -> None:
    path = tmp_path / "p.zip"
    save_model({"a": 1}, path)
    assert load_model(path) == {"a": 1}
    assert ser._jsonable(float("nan")) == "nan"
