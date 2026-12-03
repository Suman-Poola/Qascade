"""Qascade example: a boosted QCNN classifier against classical baselines, over several seeds.

Run with ``python examples/classifier_vs_classical.py``. It reports mean and standard deviation
of test accuracy over three seeds, with the circuit-execution cost, and saves a bar chart to
``classifier_vs_classical.png`` next to this script. Nothing here is a claim that a quantum
model beats a classical one: it shows how to report the comparison. Needs matplotlib.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeRegressor

from qascade import QNNBoostClassifier, QNNRegressor

N_STAGES = 5
scores: dict[str, list[float]] = {}
executions: dict[str, int] = {}

for seed in range(3):
    X, y = make_moons(100, noise=0.25, random_state=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed
    )
    candidates = {
        "Boosted QCNN": QNNBoostClassifier(
            weak_learner=QNNRegressor(max_iter=6), n_estimators=N_STAGES, random_state=seed
        ),
        "Same booster, stumps": QNNBoostClassifier(
            weak_learner=DecisionTreeRegressor(max_depth=1),
            n_estimators=N_STAGES,
            random_state=seed,
        ),
        "scikit-learn GBM": GradientBoostingClassifier(
            n_estimators=N_STAGES, max_depth=1, learning_rate=0.3, random_state=seed
        ),
        "MLP (8 units)": MLPClassifier(hidden_layer_sizes=(8,), max_iter=2000, random_state=seed),
    }
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        scores.setdefault(name, []).append(model.score(X_test, y_test))
        executions[name] = getattr(model, "n_circuit_executions_", 0)

print(f"{'model':22s} {'test accuracy':>16s} {'circuit execs':>14s}")
for name, values in scores.items():
    print(f"{name:22s} {np.mean(values):8.3f} +/- {np.std(values):.3f} {executions[name]:14,d}")

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the figure.")
else:
    names = list(scores)
    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    ax.bar(
        names,
        [np.mean(scores[n]) for n in names],
        yerr=[np.std(scores[n]) for n in names],
        capsize=4,
        color="#4c78a8",
    )
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("test accuracy (mean +/- std over 3 seeds)")
    ax.tick_params(axis="x", labelrotation=15)
    out = Path(__file__).resolve().parent / "classifier_vs_classical.png"
    fig.savefig(out, dpi=110)
    print(f"Figure written to {out}")
