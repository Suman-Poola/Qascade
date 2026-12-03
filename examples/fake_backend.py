"""Qascade example: the same model on the exact simulator and on a noisy fake IBM backend.

Run with ``python examples/fake_backend.py``. Needs the ``aer`` and ``ibm`` extras
(``pip install "qascade[aer,ibm]"``). No IBM account or network is used: ``FakeManilaV2`` is a
snapshot of a real device's topology and noise that ships with qiskit-ibm-runtime. The
circuit-execution count is the same for both engines; the predictions differ by noise.
"""

from __future__ import annotations

import numpy as np
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_ibm_runtime.fake_provider import FakeManilaV2
from sklearn.datasets import make_moons

from qascade import QNNBoostClassifier, QNNRegressor

X, y = make_moons(10, noise=0.2, random_state=0)

backend = FakeManilaV2()
pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0)
noisy = AerEstimator.from_backend(backend, options={"run_options": {"seed_simulator": 0}})

settings = {"n_qubits": 2, "max_iter": 2, "random_state": 0}
engines = {
    "built-in exact": QNNRegressor(**settings),
    "fake Manila (Aer)": QNNRegressor(**settings, estimator=noisy, pass_manager=pm, precision=0.05),
}

models = {}
for name, learner in engines.items():
    models[name] = QNNBoostClassifier(
        weak_learner=learner, n_estimators=2, max_circuit_executions=20_000, random_state=0
    ).fit(X, y)
    model = models[name]
    print(
        f"{name:20s} accuracy {model.score(X, y):.2f}  executions {model.n_circuit_executions_:,}"
    )

exact, fake = models.values()
change = np.abs(fake.decision_function(X) - exact.decision_function(X)).max()
print(f"largest change in the decision function from device and shot noise: {change:.3f}")
