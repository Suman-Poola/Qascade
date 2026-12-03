"""Qascade example: a boosted regressor with early stopping and a staged-score plot.

Run with ``python examples/regression_early_stopping.py``. It fits a boosted 4-qubit QCNN to
four features of the diabetes data, stops when the validation loss stops improving, and saves
the training and test R^2 after every stage to ``regression_early_stopping.png`` next to this
script. Needs matplotlib.
"""

from __future__ import annotations

from pathlib import Path

from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from qascade import QNNBoostRegressor, QNNRegressor

X, y = load_diabetes(return_X_y=True)
X, y = X[:120, :4], y[:120]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

model = QNNBoostRegressor(
    weak_learner=QNNRegressor(max_iter=6),
    n_estimators=10,
    n_iter_no_change=3,
    validation_fraction=0.2,
    random_state=0,
).fit(X_train, y_train)
print(f"{model.n_estimators_} of 10 stages kept; {model.n_circuit_executions_:,} executions")
print(f"test R^2 {model.score(X_test, y_test):.3f}")

train_curve = [r2_score(y_train, p) for p in model.staged_predict(X_train)]
test_curve = [r2_score(y_test, p) for p in model.staged_predict(X_test)]

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the figure.")
else:
    stages = range(1, len(train_curve) + 1)
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.plot(stages, train_curve, marker="o", label="train")
    ax.plot(stages, test_curve, marker="s", label="test")
    ax.set_xlabel("boosting stage")
    ax.set_ylabel("R^2")
    ax.set_title("Boosted QCNN regressor, staged score")
    ax.legend()
    out = Path(__file__).resolve().parent / "regression_early_stopping.png"
    fig.savefig(out, dpi=110)
    print(f"Figure written to {out}")
