# Qascade

[![PyPI version](https://img.shields.io/pypi/v/qascade)](https://pypi.org/project/qascade/) [![Supported Python versions](https://img.shields.io/pypi/pyversions/qascade)](https://pypi.org/project/qascade/) [![CI status](https://github.com/Suman-Poola/Qascade/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Suman-Poola/Qascade/actions/workflows/ci.yml) [![Licence: Apache-2.0](https://img.shields.io/pypi/l/qascade)](https://github.com/Suman-Poola/Qascade/blob/main/LICENSE)

Qascade is a Python package for gradient boosting of small quantum convolutional neural networks
(QCNNs). It follows Friedman's functional gradient boosting: each stage fits a few-qubit
parameterised circuit to the pseudo-residuals of a loss function, and the stages are added up
with a learning rate. Estimators follow the scikit-learn API (`fit`, `predict`, `score`,
`clone`, pipelines, cross-validation) and run either on a built-in exact simulator or on any
Qiskit Estimator V2 primitive.

The estimators are `QNNBoostRegressor` and `QNNBoostClassifier` (boosted quantum neural
networks). Their default weak learner, `QNNRegressor`, is a small QCNN.

**Status:** v0.1 pre-release. The API may change before 1.0.

## Installation

```bash
pip install --pre qascade
```

`--pre` is needed while the only release is a release candidate (`0.1.0rc1`).

Optional extras:

```bash
pip install "qascade[aer]"   # Qiskit Aer simulators
pip install "qascade[ibm]"   # IBM Quantum Runtime
```

From source, for development:

```bash
git clone https://github.com/Suman-Poola/Qascade
cd Qascade
pip install -e ".[dev]"
```

Qascade needs Python 3.11 or newer.

## Quickstart

```python
from qascade import QNNBoostClassifier
from sklearn.datasets import make_moons

X, y = make_moons(200, noise=0.2, random_state=0)
model = QNNBoostClassifier(n_estimators=10, random_state=0).fit(X, y)
print(model.score(X, y))
```

By default the weak learners are 4-qubit QCNNs simulated exactly with a built-in NumPy
statevector simulator. The booster itself takes only boosting parameters; circuit, optimiser
and backend settings belong to the learner, as in `weak_learner=QNNRegressor(n_qubits=6)`.

## Using a Qiskit backend

Configure the weak learner with `weak_learner=QNNRegressor(...)` and pass any Qiskit Estimator
V2 as its `estimator`. This example uses the reference `StatevectorEstimator`; an Aer
estimator, a fake-backend estimator or an IBM Runtime estimator is used the same way.

```python
from qiskit.primitives import StatevectorEstimator
from qascade import QNNBoostRegressor, QNNRegressor
from sklearn.datasets import make_regression

X, y = make_regression(30, n_features=2, noise=0.1, random_state=0)
learner = QNNRegressor(n_qubits=2, max_iter=3, estimator=StatevectorEstimator())
model = QNNBoostRegressor(weak_learner=learner, n_estimators=2, random_state=0).fit(X, y)
print(model.n_circuit_executions_)
```

## What is distinctive

- **Loss-driven boosting of circuits.** Squared, absolute, Huber, logistic, multinomial and
  user-defined losses, each through its own pseudo-residuals and a per-stage line search.
- **Bounded outputs handled.** A circuit's expectation value lies in [-1, 1] but residuals do
  not. Each learner standardises its target and fits an affine readout, and the booster rescales
  each stage by a line search.
- **Random feature subspaces.** A q-qubit learner sees at most q features per stage, so a
  problem with many features does not need that many qubits. This also gives
  `feature_importances_`.
- **A corrective step at no circuit cost.** Learner outputs on the training rows are cached, so
  all stage weights can be re-optimised together on a classical computer.
- **Budget accounting.** Every expectation value and gradient is counted in hardware-equivalent
  circuit executions, and `max_circuit_executions` stops boosting once a budget is spent.
- **Two engines behind one interface.** A fast exact simulator for development, and any Qiskit
  Estimator V2 for everything else.
- **Classical weak learners.** Any scikit-learn regressor can replace the QCNN, which gives a
  like-for-like classical control under identical boosting logic.

## Demo

[`examples/demo.py`](https://github.com/Suman-Poola/Qascade/blob/main/examples/demo.py)
compares boosted QCNNs with a classical stump learner and scikit-learn's gradient boosting on
two-moons data and writes the figure below.

![Decision boundaries of boosted QCNNs and classical controls on two-moons data](https://raw.githubusercontent.com/Suman-Poola/Qascade/main/examples/demo_decision_boundaries.png)

This is a single small train/test split. It shows that the package runs end to end; it is not a
benchmark. Qascade makes no claim of quantum advantage: the aim is a transparent, reproducible
training method, with classical baselines alongside (see decision 8 in
[DECISIONS.md](https://github.com/Suman-Poola/Qascade/blob/main/DECISIONS.md)).

## More information

- [Documentation](https://github.com/Suman-Poola/Qascade/tree/main/docs)
- [Decision log](https://github.com/Suman-Poola/Qascade/blob/main/DECISIONS.md)
- [Roadmap to 1.0](https://github.com/Suman-Poola/Qascade/blob/main/ROADMAP.md)
- [Contributing](https://github.com/Suman-Poola/Qascade/blob/main/CONTRIBUTING.md)
- [Citation](https://github.com/Suman-Poola/Qascade/blob/main/CITATION.cff)
- [Changelog](https://github.com/Suman-Poola/Qascade/blob/main/CHANGELOG.md)

## Licence

Apache-2.0. See [LICENSE](https://github.com/Suman-Poola/Qascade/blob/main/LICENSE).
