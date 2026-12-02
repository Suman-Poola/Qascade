"""Qascade demo: boosted QCNNs on two-moons, against classical controls.

Run from the repository root with ``python examples/demo.py``. Needs matplotlib for the figure.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from qascade import QNNBoostClassifier, load_model

X, y = make_moons(300, noise=0.2, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

models = {
    "Boosted 4-qubit QCNN": QNNBoostClassifier(n_estimators=12, random_state=0),
    "Boosted 4-qubit QCNN, corrective": QNNBoostClassifier(
        n_estimators=12, corrective=True, random_state=0
    ),
    "Same booster, stump learner": QNNBoostClassifier(
        n_estimators=12, weak_learner=DecisionTreeRegressor(max_depth=1), random_state=0
    ),
    "scikit-learn GBM, stumps": GradientBoostingClassifier(
        n_estimators=12, max_depth=1, learning_rate=0.3, random_state=0
    ),
}

print(f"{'model':36s} {'train':>6s} {'test':>6s} {'circuit execs':>14s} {'seconds':>8s}")
for name, model in models.items():
    start = time.perf_counter()
    model.fit(X_train, y_train)
    seconds = time.perf_counter() - start
    executions = getattr(model, "n_circuit_executions_", 0)
    print(
        f"{name:36s} {model.score(X_train, y_train):6.3f} {model.score(X_test, y_test):6.3f} "
        f"{executions:14,d} {seconds:8.1f}"
    )

qcnn = models["Boosted 4-qubit QCNN"]
staged = [np.mean(p == y_test) for p in qcnn.staged_predict(X_test)]
print("\nQCNN test accuracy after each stage:", " ".join(f"{a:.2f}" for a in staged))

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "qcnn.qascade"
    qcnn.save(path)
    restored = load_model(path)
    same = np.array_equal(restored.predict_proba(X_test), qcnn.predict_proba(X_test))
    print(f"Saved {path.stat().st_size:,} bytes; identical after reload: {same}")

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the figure.")
else:
    xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 120), np.linspace(-1.1, 1.6, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]
    shown = ["Boosted 4-qubit QCNN", "Boosted 4-qubit QCNN, corrective", "scikit-learn GBM, stumps"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for ax, name in zip(axes, shown, strict=True):
        proba = models[name].predict_proba(grid)[:, 1].reshape(xx.shape)
        ax.contourf(xx, yy, proba, levels=20, cmap="RdBu_r", alpha=0.7)
        ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="RdBu_r", edgecolor="k", s=18)
        ax.set_title(f"{name}\ntest accuracy {models[name].score(X_test, y_test):.3f}")
    out = Path(__file__).resolve().parent / "demo_decision_boundaries.png"
    fig.savefig(out, dpi=110)
    print(f"Figure written to {out}")
