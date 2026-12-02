# Qascade

Qascade is a Python package for gradient boosting of small quantum convolutional neural
networks (QCNNs). Each boosting stage fits a few-qubit parameterised circuit to the
pseudo-residuals of a loss function, and the stages are summed with a learning rate. Estimators
follow the scikit-learn API and run on a built-in exact simulator or on any Qiskit Estimator V2
primitive.

The estimators are `QNNBoostRegressor` and `QNNBoostClassifier` (boosted quantum neural
networks). Their default weak learner, `QNNRegressor`, is a small QCNN.

!!! note "Status"
    Qascade is a v0.1 pre-release. The API may change before 1.0; the [roadmap](roadmap.md)
    lists the planned changes.

## Quickstart

```python
from qascade import QNNBoostClassifier
from sklearn.datasets import make_moons

X, y = make_moons(200, noise=0.2, random_state=0)
model = QNNBoostClassifier(n_estimators=10, random_state=0).fit(X, y)
print(model.score(X, y))
```

The model is an ordinary scikit-learn estimator, so it works in pipelines, with
`cross_val_score`, and with `GridSearchCV`.

## Where to go next

- [Installation](installation.md) lists the install options and extras.
- The [user guide](user-guide.md) explains the boosting loop, weak learners, budgets, backends,
  saving and reproducibility.
- The [API reference](api.md) documents every public class and function.
- The [decision log](decisions.md) records why the package is built the way it is.
- The [roadmap](roadmap.md) lists the work planned up to version 1.0.

## Scope

Qascade makes no claim of quantum advantage. It is a training method for ensembles of small
circuits, with classical weak learners and baselines available under the same interface.
