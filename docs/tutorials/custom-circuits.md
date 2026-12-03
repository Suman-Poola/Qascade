# Tutorial: custom circuits

The default weak learner is a 4-qubit QCNN, but the circuit is yours to change. This tutorial
goes from a hand-written circuit to the built-in alternatives, and ends with what to do when a
circuit cannot be differentiated. The options are described one by one in the
[user guide](../user-guide.md#choosing-a-circuit); here they are put to work on one problem.
Every block runs as written.

## A hand-written circuit

`CircuitRegressor` trains any parameterised Qiskit circuit. You supply the circuit, say which
parameters carry the input features (one per feature, bound to the inputs after they are scaled
to `[0, pi]`), and which are trainable weights. The prediction is an affine function of the
expectation value of an observable. By default the observable is the mean of `Z` over the qubits
in `circuit.metadata["readout_qubits"]`, or over all qubits.

We fit a sine curve with two features on two qubits.

```python
import numpy as np
from qascade import CircuitRegressor
from qiskit.circuit import ParameterVector, QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(40, 2))
y = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1]

x = ParameterVector("x", 2)  # features
w = ParameterVector("w", 4)  # weights
qc = QuantumCircuit(2)
qc.ry(x[0], 0)
qc.ry(x[1], 1)
qc.ry(w[0], 0)
qc.ry(w[1], 1)
qc.cx(0, 1)
qc.rz(w[2], 1)
qc.ry(w[3], 0)

model = CircuitRegressor(qc, x, w, observable=SparsePauliOp("ZI"), max_iter=40, random_state=0).fit(
    X, y
)
print("R^2", round(model.score(X, y), 3), "weights", model.weights_.shape)
```

Qiskit orders qubits from the right, so `"ZI"` is `Z` on qubit 1. The circuit uses only `ry`,
`rz` and `cx`, so the built-in simulator can differentiate it exactly (adjoint gradients).
Gates that are Pauli rotations (`rx`, `ry`, `rz`, `p`, `rxx`, `ryy`, `rzz`, `rzx`) with angles
affine in one parameter qualify.

A `CircuitRegressor` is a scikit-learn regressor, so it can be the `weak_learner` of a booster.
Boosting then fits each stage to the residuals of the previous stages with a copy of your
circuit:

```python
from qascade import QNNBoostRegressor

booster = QNNBoostRegressor(
    weak_learner=CircuitRegressor(
        qc, x, w, observable=SparsePauliOp("ZI"), max_iter=15, random_state=0
    ),
    n_estimators=3,
    max_features=2,
    random_state=0,
).fit(X, y)
print("boosted R^2", round(booster.score(X, y), 3))
```

## The hardware-efficient ansatz

For most experiments you do not need to write the circuit. `QNNRegressor` picks its circuit by
name. `ansatz="hardware_efficient"` stacks `depth` blocks of `ry`/`rz` rotations and `cz`
entanglers on every qubit and reads out the mean of `Z` over all qubits. Unlike the QCNN, which
pools down to one qubit, it keeps every qubit in play, and it is the choice for
`multiclass="shared"`.

```python
from qascade import QNNRegressor

he = QNNRegressor(
    n_qubits=2, ansatz="hardware_efficient", depth=2, max_iter=30, random_state=0
).fit(X, y)
print("hardware-efficient R^2", round(he.score(X, y), 3))
```

## ZZ and IQP feature maps

The default feature map encodes feature `j` as a rotation on one qubit, so qubits never interact
before the trainable part. `feature_map="zz"` (Havlicek et al.) and `feature_map="iqp"` add
pairwise phases that depend on products of features, which entangles the encoding. They take at
most one feature per qubit.

```python
for name in ("angle", "zz", "iqp"):
    m = QNNRegressor(n_qubits=2, feature_map=name, max_iter=30, random_state=0).fit(X, y)
    print(f"{name:6s} R^2 {m.score(X, y):.3f}")
```

Whether a richer feature map helps is an empirical question for your data. It makes the circuit
deeper and the fit slower, so compare against the default, and against the classical baselines
in the [baselines tutorial](classical-baselines.md), before you adopt it.

## Data re-uploading

`reuploading=k` applies the feature map before each of the first `k` blocks of the ansatz,
instead of once at the start. The circuit still has one parameter per feature, but the model can
represent higher-frequency functions. It needs an ansatz with blocks, so `k` is at most `depth`
for the hardware-efficient ansatz.

```python
rp = QNNRegressor(
    n_qubits=2,
    ansatz="hardware_efficient",
    depth=2,
    reuploading=2,
    max_iter=30,
    random_state=0,
).fit(X, y)
print("re-uploading R^2", round(rp.score(X, y), 3))
```

## Registering your own ansatz or feature map

To use a circuit family by name, in a learner or a grid search, register a factory. An ansatz
factory is called as `factory(n_qubits)` and returns a circuit whose parameters are the weights.
A feature-map factory is called as `factory(n_qubits, n_features)` and returns a circuit whose
parameters are the features.

```python
from functools import partial

from qascade.circuits import hardware_efficient_ansatz, register_ansatz


def two_layer_ring(n_qubits):
    return hardware_efficient_ansatz(n_qubits, depth=2, entanglement="ring")


register_ansatz("two_layer_ring", two_layer_ring, overwrite=True)
register_ansatz(
    "ring_depth_1", partial(hardware_efficient_ansatz, depth=1, entanglement="ring"), overwrite=True
)

ring = QNNRegressor(n_qubits=3, ansatz="two_layer_ring", max_iter=20, random_state=0)
ring.fit(rng.uniform(-1, 1, size=(30, 3)), rng.uniform(size=30))
print(ring.weights_.shape)
```

The registry lives in the running process. A saved model stores only the name, so run the same
`register_ansatz` call before `load_model` in a new process.

## Gradient-free optimisers

Adam, the default, needs gradients. If a circuit has a gate that is not a Pauli rotation, or the
engine cannot differentiate it, Qascade raises an error that points to gradient-free
alternatives. `optimizer="spsa"` needs two function values per iteration whatever the number
of weights, and `"cobyla"` and `"sequential"` use no gradients either. The same holds for noisy
backends, where parameter-shift gradients are expensive.

Here is a circuit with a controlled rotation (`crx`), which is not a Pauli rotation. The
built-in simulator needs Pauli rotations, so we run it on Qiskit's reference
`StatevectorEstimator`, where Adam would need parameter-shift gradients that do not exist for
this gate. SPSA needs only function values.

```python
from qiskit.primitives import StatevectorEstimator

x1 = ParameterVector("x", 1)
w1 = ParameterVector("w", 2)
nd = QuantumCircuit(2)
nd.ry(x1[0], 0)
nd.crx(w1[0], 0, 1)
nd.ry(w1[1], 1)

X1 = rng.uniform(-1, 1, size=(30, 1))
y1 = np.cos(np.pi * (X1[:, 0] + 1) / 2)  # cosine of the encoded angle
fit = CircuitRegressor(
    nd,
    x1,
    w1,
    observable=SparsePauliOp("ZI"),
    optimizer="spsa",
    max_iter=20,
    estimator=StatevectorEstimator(),
    random_state=0,
).fit(X1, y1)
print(f"spsa: R^2 {fit.score(X1, y1):.3f}, {fit.n_iter_} iterations")
```

`"sequential"` (also called `"rotosolve"`) is the other gradient-free choice: it sweeps over the
weights and needs every weight to enter only Pauli rotations. SPSA is the general fallback. It
is noisy by design, so give it more iterations than Adam, and check `loss_curve_` to see
whether it has converged.
