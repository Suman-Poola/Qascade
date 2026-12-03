# Tutorial: classical baselines

A result for a quantum model means little on its own. Qascade is built so that classical
baselines sit next to it under the same interface, and this tutorial shows how to compare
fairly and report honestly. It makes no claim that a quantum model beats a classical one;
on small tabular problems, the classical models below usually win on accuracy and on cost.
Every block runs as written, with small settings. For a real comparison, use the larger
settings given in prose.

## The same booster with a classical weak learner

The cleanest control changes only the weak learner. The boosting loop, loss, line search,
learning rate and number of stages stay the same; a decision stump replaces the QCNN.

```python
import numpy as np
from qascade import QNNBoostClassifier, QNNRegressor
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

X, y = make_moons(120, noise=0.25, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

quantum = QNNBoostClassifier(
    weak_learner=QNNRegressor(max_iter=10), n_estimators=5, random_state=0
).fit(X_train, y_train)
stumps = QNNBoostClassifier(
    weak_learner=DecisionTreeRegressor(max_depth=1), n_estimators=5, random_state=0
).fit(X_train, y_train)
print("QCNN learner  ", round(quantum.score(X_test, y_test), 3), quantum.n_circuit_executions_)
print("stump learner ", round(stumps.score(X_test, y_test), 3), stumps.n_circuit_executions_)
```

The stump learner costs zero circuit executions, since no circuit runs. Always print the cost
next to the score.

## scikit-learn's gradient boosting and an MLP

Add the standard classical models. `GradientBoostingClassifier` with the same number of stages
is the natural reference, and a small neural network is the other common one. All three are
scikit-learn classifiers, so one loop scores them.

```python
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

models = {
    "Qascade QCNN": quantum,
    "scikit-learn GBM (stumps)": GradientBoostingClassifier(
        n_estimators=5, max_depth=1, learning_rate=0.3, random_state=0
    ).fit(X_train, y_train),
    "scikit-learn GBM (depth 3)": GradientBoostingClassifier(
        n_estimators=50, max_depth=3, random_state=0
    ).fit(X_train, y_train),
    "MLP (8 units)": MLPClassifier(hidden_layer_sizes=(8,), max_iter=2000, random_state=0).fit(
        X_train, y_train
    ),
}
for name, model in models.items():
    print(f"{name:28s} test accuracy {model.score(X_test, y_test):.3f}")
```

Report a baseline that is well tuned, not only one that matches the quantum model's
size. The depth-3 forest above uses far more capacity than five stumps, which is the point:
a reader should see both.

## A classical surrogate and a same-budget comparison

Two comparisons answer different questions.

- **Same model size.** Match the stages, learning rate and loss, and change the learner. The
  stump control above does this.
- **Same cost.** Give each model the same budget. A quantum model's budget is
  `max_circuit_executions`; a classical model's is its fit time or number of arithmetic
  operations, which are not comparable units. State both costs rather than pretending to
  equate them. A useful, concrete check is a *classical surrogate*: fit a classical model that
  mimics the fitted quantum model's predictions and see how well it reproduces them. If a small
  classical model reproduces the boosted circuits, the circuits are doing nothing a classical
  model cannot do on that data.

```python
from sklearn.ensemble import GradientBoostingRegressor

teacher = quantum.decision_function(X_train)
surrogate = GradientBoostingRegressor(n_estimators=30, max_depth=2, random_state=0).fit(
    X_train, teacher
)
fidelity = np.corrcoef(surrogate.predict(X_test), quantum.decision_function(X_test))[0, 1]
agree = np.mean((surrogate.predict(X_test) > 0) == quantum.predict(X_test).astype(bool))
print(f"surrogate correlation {fidelity:.3f}, label agreement {agree:.3f}")
```

## Cross-validation and grid search

The boosters are ordinary scikit-learn estimators, so `cross_val_score` and `GridSearchCV` work.
A single split is a noisy estimate, so use cross-validation with several folds. The learner's
settings are reached as `weak_learner__<name>`.

```python
from sklearn.model_selection import GridSearchCV, cross_val_score

qascade_cv = cross_val_score(
    QNNBoostClassifier(weak_learner=QNNRegressor(max_iter=5), n_estimators=3, random_state=0),
    X,
    y,
    cv=3,
)
gbm_cv = cross_val_score(
    GradientBoostingClassifier(n_estimators=3, max_depth=1, random_state=0), X, y, cv=3
)
print("Qascade", qascade_cv.round(3), "GBM", gbm_cv.round(3))

grid = GridSearchCV(
    QNNBoostClassifier(weak_learner=QNNRegressor(max_iter=5), n_estimators=3, random_state=0),
    {"learning_rate": [0.1, 0.5], "weak_learner__n_qubits": [2, 4]},
    cv=2,
).fit(X, y)
print(grid.best_params_)
```

A grid search multiplies the cost by the number of settings times the number of folds. Tune the
baselines with the same effort you give the quantum model, or the comparison favours whichever
got more tuning.

## Honest reporting

A checklist for a table or a paper:

1. **Several seeds.** Report the mean and standard deviation over seeds (different
   `random_state` for the model and different splits), not the best run. The loop below shows
   the pattern.
2. **Cost next to accuracy.** Give `n_circuit_executions_` for the quantum model and the fit
   time for every model, and say that simulation time is not hardware time.
3. **Baselines tuned alike.** Same data, same splits, same tuning budget.
4. **Matched and unmatched sizes.** Show the stump control and a stronger classical model.
5. **Say what you simulated.** Exact simulator, shot noise, a device noise model, or hardware,
   and the qubit count.
6. **No advantage claims** from small simulated problems. A win on a toy dataset is a fact about
   the dataset.

```python
scores: dict[str, list[float]] = {}
executions: dict[str, int] = {}
for seed in range(3):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    candidates = {
        "Qascade QCNN": QNNBoostClassifier(
            weak_learner=QNNRegressor(max_iter=5), n_estimators=3, random_state=seed
        ),
        "scikit-learn GBM": GradientBoostingClassifier(
            n_estimators=3, max_depth=1, learning_rate=0.3, random_state=seed
        ),
    }
    for name, model in candidates.items():
        model.fit(Xa, ya)
        scores.setdefault(name, []).append(model.score(Xb, yb))
        executions[name] = getattr(model, "n_circuit_executions_", 0)
for name, values in scores.items():
    print(
        f"{name:18s} {np.mean(values):.3f} +/- {np.std(values):.3f}  executions {executions[name]}"
    )
```

With three seeds the standard deviation is itself uncertain, so use more seeds (at least 10) for
anything you publish; the settings above are only for speed.
