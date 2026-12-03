# Tutorial: a first model

This tutorial fits a regression and a classification model on small scikit-learn datasets,
scores them, reads the circuit-execution count, looks at predictions stage by stage, stops
early, and saves and loads a model. Every block runs as written, in order, in one session. The
settings are small so that it finishes in seconds; the [user guide](../user-guide.md) explains
each option in depth.

## Install

```bash
pip install --pre qascade
```

Qascade needs Python 3.11 or newer. See [Installation](../installation.md) for the optional
`aer` and `ibm` extras, which the [hardware tutorial](ibm-hardware.md) uses.

## A regression model

`QNNBoostRegressor` follows the scikit-learn API. Its default weak learner is a 4-qubit QCNN,
which is simulated exactly by the built-in engine. We use the diabetes data, restricted to
four features so that each qubit encodes one feature.

```python
from qascade import QNNBoostRegressor, QNNRegressor
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True)
X = X[:200, :4]
y = y[:200]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

reg = QNNBoostRegressor(weak_learner=QNNRegressor(max_iter=10), n_estimators=6, random_state=0).fit(
    X_train, y_train
)
print("R^2 train", round(reg.score(X_train, y_train), 3))
print("R^2 test ", round(reg.score(X_test, y_test), 3))
```

`score` is the usual R^2. With so few stages and iterations the model is only a rough fit; the
point here is the workflow. Pass `QNNRegressor(max_iter=50)` and more `n_estimators` for a
serious run.

## A classification model

`QNNBoostClassifier` handles binary and multiclass problems. Here we use the breast-cancer
data with four features, rescaled by the learner (features are mapped to `[0, pi]` using the
training rows).

```python
from qascade import QNNBoostClassifier
from sklearn.datasets import load_breast_cancer

Xc, yc = load_breast_cancer(return_X_y=True)
Xc = Xc[:200, :4]
yc = yc[:200]
Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    Xc, yc, test_size=0.3, stratify=yc, random_state=0
)

clf = QNNBoostClassifier(
    weak_learner=QNNRegressor(max_iter=10), n_estimators=6, random_state=0
).fit(Xc_train, yc_train)
print("accuracy", round(clf.score(Xc_test, yc_test), 3))
print(clf.predict_proba(Xc_test[:3]).round(3))
```

## Reading the cost

A quantum model costs circuit executions, so Qascade counts them. The unit is a
*hardware-equivalent circuit execution*: one expectation value is one execution, and a gradient
adds two executions per shifted gate occurrence per sample, which is what the parameter-shift
rule needs on a device. The built-in simulator does not run those circuits, but it reports the
number the hardware would have needed.

```python
print(clf.n_circuit_executions_)
print(clf.usage_.as_dict())
```

`n_circuit_executions_` is the total spent inside `fit`; `usage_` breaks it into expectation
values, gradient samples and circuit executions. Compare this figure, not the wall-clock time
of the simulator, when you plan a hardware run. To cap it, set `max_circuit_executions`, as in
the [hardware tutorial](ibm-hardware.md).

## Predictions stage by stage

A boosted model is a sum of stages, so you can see how it improves as stages are added.
`staged_predict` yields the predictions after stage 1, 2, and so on.

```python
import numpy as np

staged = [np.mean(p == yc_test) for p in clf.staged_predict(Xc_test)]
print([round(float(a), 2) for a in staged])
```

`staged_predict_proba` and `staged_decision_function` work the same way, and the regressor's
`staged_predict` gives the predictions to score with any metric.

```python
from sklearn.metrics import r2_score

print([round(r2_score(y_test, p), 2) for p in reg.staged_predict(X_test)])
```

## Early stopping

Rather than guess `n_estimators`, set a generous value and let a validation set decide.
`n_iter_no_change=3` holds out `validation_fraction` of the training rows and stops when the
validation loss has not improved for three stages. The model keeps the stages up to the best
one.

```python
stopper = QNNBoostRegressor(
    weak_learner=QNNRegressor(max_iter=10),
    n_estimators=15,
    n_iter_no_change=3,
    validation_fraction=0.2,
    random_state=0,
).fit(X_train, y_train)
print(stopper.n_estimators_, "of 15 stages kept")
print(stopper.validation_score_.round(2))
```

## Saving and loading

`save` writes one zip file; `load_model` reads it back. The restored model predicts exactly as
the original did.

```python
import tempfile
from pathlib import Path

from qascade import load_model

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "classifier.qascade"
    clf.save(path)
    restored = load_model(path)
    print(np.array_equal(restored.predict_proba(Xc_test), clf.predict_proba(Xc_test)))
```

A model file contains a pickle, so only load files you trust. Backend objects are never saved;
see "Saving and loading" in the user guide for re-attaching an estimator.

## Where next

- [Running on IBM hardware](ibm-hardware.md): noise models, cost caps, checkpoints.
- [Custom circuits](custom-circuits.md): your own circuit as the weak learner.
- [Classical baselines](classical-baselines.md): how to report results honestly.
