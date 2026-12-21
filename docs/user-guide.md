# User guide

This guide explains the ideas behind Qascade and how to control them. Every code block runs
as written. The class and function signatures are in the [API reference](api.md).

## The boosting loop

Qascade implements Friedman-style functional gradient boosting. Starting from a constant
prediction `F_0`, each stage `m` does the following:

1. Compute pseudo-residuals, the negative gradient of the loss at the current prediction.
2. Fit a weak learner `h_m` to the residuals by least squares, on a row and feature subsample.
3. Find the step `gamma_m` that minimises the loss along `h_m` (the line search).
4. Update `F_m(x) = F_{m-1}(x) + learning_rate * gamma_m * h_m(x)`.

The default weak learner is a small QCNN. Because a circuit's expectation value lies in
[-1, 1] while residuals do not, each learner standardises its target and fits a closed-form
affine readout, and the line search rescales each stage.

```python
from qascade import QNNBoostRegressor, QNNRegressor
from sklearn.datasets import make_regression

X, y = make_regression(60, n_features=3, noise=0.1, random_state=0)
reg = QNNBoostRegressor(weak_learner=QNNRegressor(max_iter=10), n_estimators=4, random_state=0).fit(
    X, y
)
print(reg.n_estimators_, reg.score(X, y))
```

`QNNBoostClassifier` handles binary problems with the logistic loss and multiclass problems
with the multinomial loss (one learner per class per stage). It provides `predict_proba`,
`decision_function` and the staged variants.

```python
from qascade import QNNBoostClassifier, QNNRegressor
from sklearn.datasets import make_moons

X, y = make_moons(100, noise=0.2, random_state=0)
clf = QNNBoostClassifier(
    weak_learner=QNNRegressor(max_iter=10), n_estimators=4, random_state=0
).fit(X, y)
print(clf.predict_proba(X[:3]))
print([round(float((p == y).mean()), 2) for p in clf.staged_predict(X)])
```

### Losses

Regression losses are `"squared_error"` (default), `"absolute_error"`, `"huber"`,
`"quantile"` and `"poisson"`.
Classification uses `"log_loss"`. You can also pass an instance of a loss class from
`qascade.losses`, including `CustomLoss` for a loss of your own. The gradient function returns
the derivative of the loss with respect to the raw prediction.

```python
import numpy as np
from qascade import QNNBoostRegressor, QNNRegressor
from qascade.losses import CustomLoss
from sklearn.datasets import make_regression

X, y = make_regression(40, n_features=2, noise=0.1, random_state=0)
quartic = CustomLoss(lambda y, f: (y - f) ** 4, lambda y, f: -4 * (y - f) ** 3, name="quartic")
reg = QNNBoostRegressor(
    loss=quartic, weak_learner=QNNRegressor(max_iter=5), n_estimators=3, random_state=0
).fit(X, y)
print(np.isfinite(reg.predict(X)).all())
```

#### Quantile and Poisson losses

`"quantile"` is the pinball loss at `alpha=0.9`; pass `QuantileLoss(alpha=0.5)` for another
level. Its initial prediction is the weighted `alpha`-quantile of `y`, and the line search is
exact (a weighted quantile of the ratios `residual / output`), so about a fraction `alpha` of
the training targets ends up below the predictions. `"poisson"` is the half Poisson deviance
with a log link for counts and rates: `y` must be non-negative with a positive sum, the boosted
raw score is the log of the mean, and `predict` and `staged_predict` return its exponential, so
they are always positive.

```python
import numpy as np
from qascade import QNNBoostRegressor
from qascade.losses import QuantileLoss
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
X = rng.uniform(size=(80, 2))
counts = rng.poisson(np.exp(1 + X[:, 0]))
tree = DecisionTreeRegressor(max_depth=2)
poisson = QNNBoostRegressor(loss="poisson", weak_learner=tree, n_estimators=5).fit(X, counts)
upper = QNNBoostRegressor(loss=QuantileLoss(0.8), weak_learner=tree, n_estimators=5).fit(X, counts)
print(bool((poisson.predict(X) > 0).all()), round(float((counts < upper.predict(X)).mean()), 1))
```

#### Class weights

`QNNBoostClassifier(class_weight="balanced")` (or a dict from label to weight) works as in
scikit-learn: the weights are computed from `y` and multiplied into `sample_weight`, so they
act on the initial prediction, every weak-learner fit, the line search, the training loss and
the early-stopping validation loss of the internal split. The default `None` changes nothing.

```python
from qascade import QNNBoostClassifier
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeRegressor

X, y = make_classification(80, n_features=4, weights=[0.9], random_state=0)
clf = QNNBoostClassifier(
    class_weight="balanced", weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=5
).fit(X, y)
print(clf.predict(X).mean() > 0.1)
```

### Optimisers

Each `QNNRegressor` is trained with the optimiser named by its `optimizer`: `"adam"` (default,
uses gradients), `"spsa"` (two function values per iteration, no gradients needed), `"cobyla"`
or `"lbfgs"`, or an instance from `qascade.optimizers`. `max_iter` is the number of optimiser
iterations per learner, and `learning_rate_init` is the step size of Adam (it is ignored, with
a warning, for the other optimisers). These are settings of the learner, so they are passed as
`weak_learner=QNNRegressor(optimizer="spsa", max_iter=30)`.

## Weak learners

### Quantum circuits

Without a `weak_learner`, each stage trains a `QNNRegressor()` with its default settings.
To change them, pass a configured learner: `weak_learner=QNNRegressor(n_qubits=6, depth=2,
max_iter=50)`. Its other settings are `conv_reps`, `share_weights`, `feature_map`, `ansatz`,
`reuploading`, `optimizer`, `learning_rate_init`, `estimator`, `pass_manager` and `precision`.
Features are
scaled to [0, pi] using the training rows and encoded as rotation angles; values outside the
training range fold back periodically, and `clip_inputs=True` clips them to the range instead.
Every qubit count of
at least two works, not only powers of two.

The booster keeps only boosting parameters, so `GridSearchCV` reaches the learner's settings
as `weak_learner__n_qubits`, `weak_learner__max_iter` and so on, as in scikit-learn's own
ensembles.

!!! note "Removed booster parameters"
    Qascade 0.1 also accepted `n_qubits`, `depth`, `conv_reps`, `share_weights`, `feature_map`,
    `ansatz`, `optimizer`, `max_iter`, `estimator`, `pass_manager` and `precision` on the
    boosters. They were deprecated in 0.5 and removed in 1.0, so passing them raises a
    `TypeError`; set them on the weak learner instead. `QNNRegressor(learning_rate=...)` was
    likewise replaced by `learning_rate_init`. Models saved by earlier versions still load.

### Choosing a circuit

`QNNRegressor` picks its circuit by name. `ansatz="qcnn"` (the default) pools the qubits down
to a readout; `ansatz="hardware_efficient"` stacks layers of `ry`/`rz` rotations and `cz`
entanglers on every qubit and reads out the mean of `Z` over all of them. `depth` is the number
of rotation-plus-entangler blocks (default 2); `conv_reps` and `share_weights` belong to the
QCNN, and combining them with the hardware-efficient ansatz raises a `ValueError`. For another
entangling pattern, call `qascade.circuits.hardware_efficient_ansatz(n, entanglement="ring")`
(or `"full"`) yourself and register it, as shown below.

```python
import numpy as np
from qascade import QNNRegressor

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(30, 2))
y = np.sin(2 * X[:, 0]) + X[:, 1]
model = QNNRegressor(
    n_qubits=2, ansatz="hardware_efficient", depth=2, max_iter=5, random_state=0
).fit(X, y)
print(model.weights_.shape)
```

**Data re-uploading.** `reuploading=k` applies the feature map before each of the first `k`
blocks of the ansatz instead of once at the start, always with the same data columns, so the
circuit still has one parameter per feature. It needs an ansatz with blocks, so `k` is at most
`depth` with `"hardware_efficient"`; the QCNN raises a `ValueError` for `k > 1`, because its
qubits are pooled away. The default `1` changes nothing. Re-uploading puts data after trainable
gates, so the built-in simulator takes its per-row gradient path (still exact).

```python
model = QNNRegressor(
    n_qubits=2, ansatz="hardware_efficient", depth=2, reuploading=2, max_iter=5, random_state=0
).fit(X, y)
print(model.predict(X[:2]).shape)
```

**ZZ and IQP feature maps.** `feature_map="zz"` is the ZZ map of Havlicek et al. and equals
Qiskit's `zz_feature_map` (two repetitions, `"full"` entanglement) for the same inputs: `H` and
`P(2 x_i)` on each qubit, then a ZZ interaction with angle `2 (pi - x_i)(pi - x_j)` for each
pair. `feature_map="iqp"` applies `H`, `P(x_i)` and a ZZ phase `x_i x_j` per pair (one
repetition). Both take at most one feature per qubit (more raises a `ValueError`), and the
features pass through `input_scaling` first, so the products use the scaled angles. The
products are computed before the circuit and bound as extra parameters, because the built-in
simulator needs each gate angle to be affine in one parameter; a feature map declares such
derived parameters with a picklable callable in `circuit.metadata["feature_transform"]`, which
the learner applies in `fit` and `predict`. The derived parameters are reused at every
re-upload, and the data still precedes the trainable gates, so batch collapse applies without
re-uploading. For other options, wrap the function:
`feature_map=partial(zz_feature_map, reps=1, entanglement="linear")`.

```python
model = QNNRegressor(n_qubits=2, feature_map="zz", max_iter=5, random_state=0).fit(X, y)
print(model.predict(X[:2]).shape)
```

**Registering your own.** `register_ansatz(name, factory)` and `register_feature_map(name,
factory)` make a circuit available by name. An ansatz factory is called as
`factory(n_qubits) -> QuantumCircuit` (its parameters are the weights); a feature-map factory as
`factory(n_qubits, n_features) -> QuantumCircuit` (its parameters are the features). Registering
an existing name raises unless `overwrite=True`, and the built-in names cannot be replaced. The
registry lives in the process: a saved model stores only the name, so run the same
`register_*` call before `load_model`.

```python
from functools import partial

from qascade.circuits import hardware_efficient_ansatz, register_ansatz

register_ansatz("he_ring", partial(hardware_efficient_ansatz, entanglement="ring"), overwrite=True)
model = QNNRegressor(n_qubits=3, ansatz="he_ring", max_iter=3, random_state=0).fit(X, y)
print(model.weights_.shape)
```

### Classical weak learners

Any scikit-learn regressor can be the weak learner. The boosting logic is unchanged, which
gives a like-for-like classical control, and it lets you test a pipeline quickly without any
circuit simulation.

```python
from qascade import QNNBoostClassifier
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeRegressor

X, y = make_moons(100, noise=0.2, random_state=0)
control = QNNBoostClassifier(
    n_estimators=5, weak_learner=DecisionTreeRegressor(max_depth=1), random_state=0
).fit(X, y)
print(control.score(X, y), control.n_circuit_executions_)
```

### Custom circuits

`qascade.learners.CircuitRegressor` trains any parameterised Qiskit circuit and can be passed as
a `weak_learner`. `qascade.circuits` provides the building blocks (`angle_feature_map`,
`zz_feature_map`, `iqp_feature_map`, `qcnn_ansatz`, `hardware_efficient_ansatz`, `build_qcnn`).

## Feature subspaces

A learner with `q` qubits can encode at most `q` features per rotation axis. With
`max_features=None` the booster gives each stage a random feature subset no larger than the
learner's capacity, redrawn every stage, so a problem with many features does not need that
many qubits. `max_features` also accepts an integer, a fraction in (0, 1] or `"sqrt"`.

The subsets give a coarse `feature_importances_`: each stage's training-loss reduction is split
equally among the features it used, summed and normalised. For a more reliable measure use
`sklearn.inspection.permutation_importance`.

```python
from qascade import QNNBoostRegressor, QNNRegressor
from sklearn.datasets import make_regression

X, y = make_regression(60, n_features=8, n_informative=2, noise=0.1, random_state=0)
reg = QNNBoostRegressor(
    weak_learner=QNNRegressor(n_qubits=2, max_iter=5), n_estimators=4, random_state=0
).fit(X, y)
print(reg.feature_importances_.round(2))
```

Setting `subsample` below 1 also draws a row subset per stage and records the out-of-bag
improvement in `oob_improvement_`.

## Line search and the corrective step

With `line_search=True` (default) each stage's step is the loss minimiser along the learner's
output; with `False` the step is 1. This costs no circuit executions.

With `corrective=True`, after each stage all stage weights are re-optimised jointly, minimising
the loss plus `corrective_l2` times the squared norm of the weights. The learners' outputs on
the training rows are cached, so this runs entirely on a classical computer and costs no
further circuit executions. Only the stage weights change, not the circuit parameters.
Staged predictions remain exact.

```python
from qascade import QNNBoostClassifier, QNNRegressor
from sklearn.datasets import make_moons

X, y = make_moons(100, noise=0.2, random_state=0)
learner = QNNRegressor(max_iter=10)
plain = QNNBoostClassifier(weak_learner=learner, n_estimators=4, random_state=0).fit(X, y)
corr = QNNBoostClassifier(
    weak_learner=learner, n_estimators=4, corrective=True, random_state=0
).fit(X, y)
print(plain.n_circuit_executions_, corr.n_circuit_executions_)
```

## Budgets

Circuit cost is reported in hardware-equivalent circuit executions, defined identically for
both engines so that budgets are comparable across backends. One expectation value is one
execution; a gradient costs two additional executions for every shifted gate occurrence per
sample, which is what the parameter-shift rule needs on hardware.

After fitting, `model.n_circuit_executions_` holds the total and `model.usage_` a
`ResourceUsage` with the breakdown. Predicting also runs circuits on hardware, and a learner's
`usage_` keeps counting during `predict`.

Set `max_circuit_executions` to cap the executions spent inside `fit`.
`n_circuit_executions_` is that figure: learner training plus the
predictions the booster makes while fitting, accumulated across `warm_start` fits. Your own
`predict` calls between fits do not count against the budget, although they raise the learners'
counters (and so `usage_` after the next fit). A budget of zero gives a zero-stage model that predicts the baseline.

With Qascade learners the cap is hard: `n_circuit_executions_` never exceeds the budget. Before each
stage the remaining budget is split evenly between the stage's learners; each keeps back the cost of
the predictions the booster runs on it (training rows, plus validation rows with early stopping) and
gets the rest as its own `max_circuit_executions`, so a learner stops inside its optimisation, keeping
the weights of its last completed iteration (`budget_exhausted_` is then true). A stage that cannot
even pay for its readout is not started. A weak learner with a smaller budget of its own keeps it.
Third-party weak learners without a `max_circuit_executions` parameter are only checked between
stages, so the last stage can overshoot.

```python
from qascade import QNNBoostClassifier, QNNRegressor
from sklearn.datasets import make_moons

X, y = make_moons(100, noise=0.2, random_state=0)
model = QNNBoostClassifier(
    weak_learner=QNNRegressor(max_iter=5),
    n_estimators=20,
    max_circuit_executions=50_000,
    random_state=0,
).fit(X, y)
print(model.n_estimators_, model.n_circuit_executions_)
print(model.usage_.as_dict())
```

## Cheaper multiclass

With `K > 2` classes the booster fits `K` learners per stage, one for each class, so a stage costs
`K` times the circuit executions of a binary stage. `multiclass="shared"` fits one circuit per stage
instead: a single set of weights, read out by `K` single-qubit `Z` observables on `K` different
qubits. They all commute, so one measurement basis gives the `K` values and a stage costs about `1/K`
of the executions. The weights minimise the sum of the `K` squared errors against the `K` columns of
the negative gradient, and each output gets its own closed-form affine readout.

The price is capacity: `K` outputs share one circuit and one set of weights. With the
hardware-efficient ansatz and 10 stages, iris (4 qubits) reached 0.973 training accuracy against
0.98 for the default, at exactly a third of the executions, but a harder 4-class problem (6
qubits, 200 rows) fell from 0.76 to 0.625 at a quarter. Treat the option as a way to cut the cost
of a multiclass fit, or to spend the savings on more stages or iterations, and compare both modes
on your data; it is not a way to gain accuracy.

The circuit needs at least `K` readout qubits. The default QCNN reads out a single qubit, so use
`ansatz="hardware_efficient"`, which reads out every qubit, with `n_qubits >= K` (or a shallower
QCNN with enough qubits left after pooling). Otherwise `fit` raises a `ValueError` that says so.
The weak learner must be `None` or a `QNNRegressor`, whose settings are copied. Binary problems
ignore the option, a stage has one learner (so `n_jobs` has nothing to run in parallel inside it),
and `max_circuit_executions` gives that learner the whole remaining budget. Everything else
(early stopping, `subsample`, `class_weight`, the corrective step, `warm_start`, monitors,
checkpoints, saving) works as before; `warm_start` cannot switch between the two modes.

```python
from qascade import QNNBoostClassifier, QNNRegressor
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
learner = QNNRegressor(n_qubits=4, ansatz="hardware_efficient", max_iter=15, random_state=0)
for mode in ("independent", "shared"):
    model = QNNBoostClassifier(
        weak_learner=learner, multiclass=mode, n_estimators=10, random_state=0
    ).fit(X, y)
    print(mode, model.n_circuit_executions_, round(model.score(X, y), 3))
```

## Engines and Qiskit backends

Two engines sit behind one interface:

- With `estimator=None` (the default of `QNNRegressor`), a built-in NumPy statevector simulator
  is used. It is exact, noiseless and fast, with adjoint gradients.
- With any Qiskit `BaseEstimatorV2` as the learner's `estimator`, Qascade uses a primitives engine with
  batched parameter-shift gradients. This covers the reference `StatevectorEstimator`, Aer,
  fake-backend noise models and IBM Runtime. Version 1 primitives are not supported.

```python
from qiskit.primitives import StatevectorEstimator
from qascade import QNNBoostRegressor, QNNRegressor
from sklearn.datasets import make_regression

X, y = make_regression(30, n_features=2, noise=0.1, random_state=0)
learner = QNNRegressor(n_qubits=2, max_iter=3, estimator=StatevectorEstimator())
reg = QNNBoostRegressor(weak_learner=learner, n_estimators=2, random_state=0).fit(X, y)
print(reg.n_circuit_executions_)
```

For hardware, give the learner a `pass_manager` (for example from
`generate_preset_pass_manager`) so that circuits are transpiled once to the backend's native
gates, and `precision` to set the target precision of each estimate. `precision` is passed as
the run-level argument of the estimator, never per circuit, as IBM Runtime requires. Both only
apply together with an Estimator primitive; passing them with `estimator=None` raises an
error.

```python
from qiskit.primitives import StatevectorEstimator
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qascade import QNNBoostRegressor, QNNRegressor
from sklearn.datasets import make_regression

backend = GenericBackendV2(num_qubits=4, seed=0)
pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
X, y = make_regression(20, n_features=2, noise=0.1, random_state=0)
learner = QNNRegressor(
    n_qubits=2,
    max_iter=2,
    estimator=StatevectorEstimator(),
    pass_manager=pm,
    precision=0.0,
)
reg = QNNBoostRegressor(weak_learner=learner, n_estimators=1, random_state=0).fit(X, y)
print(reg.n_circuit_executions_)
```

Gradients through a primitive use parameter shift, which needs two circuits per gate per
sample, so primitives are much slower than the built-in simulator. Use the built-in engine
while developing, and the circuit-execution count to plan hardware runs. Circuits with gates
that are not Pauli rotations need the `"spsa"` optimiser, and Qascade says so in its error
message.

### The Rust backend

The built-in `StatevectorEngine` has two backends: the NumPy reference and, when the optional
package `qascade-rust` is installed (`pip install "qascade[rust]"`), a Rust one that runs the
forward pass, the observables and the adjoint gradients several times faster on one core and
spreads samples over all cores. Both give the same expectation values, gradients and circuit
counts, to about 1e-12.

```python
from qascade import QNNRegressor
from qascade.execution import StatevectorEngine

engine = StatevectorEngine(backend="auto", num_threads=2)
print(engine)  # shows whether Rust or NumPy is in use
learner = QNNRegressor(n_qubits=2, max_iter=2, estimator=engine)
```

- `backend="auto"` (the default) uses Rust when it is installed and its interface version
  matches, and NumPy otherwise. `"numpy"` always uses NumPy. `"rust"` raises an `ImportError`
  that names `pip install qascade[rust]` when the extension is missing.
- The environment variable `QASCADE_STATEVECTOR_BACKEND` (`auto`, `numpy` or `rust`) replaces
  `"auto"`; an explicit `backend="numpy"` or `"rust"` is never overridden. Set it to `numpy` to
  force the reference engine, for example in a test run.
- `num_threads` is the number of threads Rust uses over samples; `None` uses all cores. Results
  do not depend on it, because rows are summed in a fixed order. The boosters' `n_jobs` runs
  several learners at once, and each starts its own Rust threads, so with `n_jobs > 1` set
  `num_threads` to about the number of cores divided by `n_jobs`.
- `compile(...).backend` tells which backend a compiled circuit uses.

### Sessions and batch mode

IBM Runtime groups jobs in two ways, and the choice depends on whether the jobs depend on each
other.

- Use a `Session` for iterative fitting. Each optimiser step needs the result of the previous
  one, so the jobs form a chain. Qiskit describes a session as a group of iterative calls, and
  the scheduler prioritises the jobs after the first one in it.
- Use a `Batch` for independent jobs, such as predicting many rows or fitting several
  independent models. Qiskit describes batch jobs as independent, with classical compilation
  run in parallel and little delay between jobs.

Qascade needs no code of its own for either. Pass `EstimatorV2(mode=session)` or
`EstimatorV2(mode=batch)` as the learner's `estimator`. A session also works with fake backends
in local testing mode, so the first example below runs without an account. The IBM examples
after it differ only in how the backend is chosen, and are skipped by the documentation tests.

```python
from pathlib import Path

from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import Batch, EstimatorV2, Session
from qiskit_ibm_runtime.fake_provider import FakeManilaV2
from qascade import QNNBoostClassifier, QNNRegressor, load_model
from qascade.callbacks import Checkpoint
from sklearn.datasets import make_moons

backend = FakeManilaV2()  # local testing mode: no account and no network
pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0)
X, y = make_moons(4, noise=0.2, random_state=0)
path = Path("run.qascade")

with Session(backend=backend) as session:
    learner = QNNRegressor(
        n_qubits=2,
        max_iter=1,
        random_state=0,
        precision=0.05,
        estimator=EstimatorV2(mode=session),
        pass_manager=pm,
    )
    model = QNNBoostClassifier(weak_learner=learner, n_estimators=1, random_state=0)
    model.fit(X, y, monitor=Checkpoint(path))

# A new session, for example after the first one ended early.
with Session(backend=backend) as session:
    estimator = EstimatorV2(mode=session)
    model = load_model(path, estimator=estimator, pass_manager=pm)
    model.set_params(warm_start=True, n_estimators=2)
    model.fit(X, y, monitor=Checkpoint(path))
    print(model.n_estimators_, model.n_circuit_executions_)

with Batch(backend=backend) as batch:
    model.attach(estimator=EstimatorV2(mode=batch), pass_manager=pm)
    print(model.predict(X))
```

On IBM hardware, the first part of the workflow is a fit inside one session, with a checkpoint
after every stage. If the session ends before the fit does (its time limit, a cancellation or
an error), the checkpoint holds every stage that finished.

<!-- docs-test: skip -->
```python
from pathlib import Path

from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import Batch, EstimatorV2, QiskitRuntimeService, Session
from qascade import QNNBoostClassifier, QNNRegressor, load_model
from qascade.callbacks import Checkpoint
from sklearn.datasets import make_moons

service = QiskitRuntimeService()  # uses the account saved with save_account()
backend = service.least_busy(operational=True, simulator=False, min_num_qubits=4)
pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
X, y = make_moons(100, noise=0.2, random_state=0)
path = Path("run.qascade")

with Session(backend=backend) as session:
    learner = QNNRegressor(
        n_qubits=4,
        max_iter=5,
        random_state=0,
        precision=0.05,
        estimator=EstimatorV2(mode=session),
        pass_manager=pm,
    )
    model = QNNBoostClassifier(
        weak_learner=learner, n_estimators=20, max_circuit_executions=50_000, random_state=0
    )
    model.fit(X, y, monitor=Checkpoint(path))
```

Resume in a new session. Loading the checkpoint with `estimator` and `pass_manager` attaches
them to the fitted stages and to the `weak_learner` template that the remaining stages are
cloned from.

<!-- docs-test: skip -->
```python
with Session(backend=backend) as session:
    estimator = EstimatorV2(mode=session)
    model = load_model(path, estimator=estimator, pass_manager=pm)
    model.set_params(warm_start=True, n_estimators=20)
    model.fit(X, y, monitor=Checkpoint(path))
```

Batch mode suits prediction, because every row is an independent expectation value, and the
primitive engine sends them as a set of jobs. Attach a batch to the fitted model:

<!-- docs-test: skip -->
```python
X_new, _ = make_moons(1000, noise=0.2, random_state=1)
with Batch(backend=backend) as batch:
    model.attach(estimator=EstimatorV2(mode=batch), pass_manager=pm)
    proba = model.predict_proba(X_new)
```

Practical notes:

- `precision` maps to shots. The Estimator takes it as a run-level argument, and IBM Runtime
  uses `ceil(1 / precision**2)` shots for each expectation value, so `precision=0.05` gives 400
  shots and a smaller value costs more.
- `max_circuit_executions` bounds the cost. With Qascade learners it is a hard cap, enforced inside
  each stage's optimisation (see "Budgets").
  `usage_` on each learner and `n_circuit_executions_` on the booster count hardware-equivalent
  executions (see "Budgets"), not shots or seconds. To estimate a run, fit a small version on
  a fake backend and read `usage_.as_dict()`.
- Leave `n_jobs` at `None` with a hardware session. The boosters use joblib threads to fit the
  outputs of a multi-class classifier and to predict over stages, so several threads would
  submit jobs to the same session at once. Qascade does not lock the estimator (its only lock
  guards the usage counters), and the Qiskit Runtime sources installed with this version do not
  document that one session accepts concurrent submissions. For many independent jobs, use
  `Batch` as above, which Qiskit documents as the faster way to run them. The built-in engine
  gives the same results for any `n_jobs`.

## PennyLane and Cirq engines

Two more engines sit behind the same interface and give access to those frameworks'
simulators and devices. Install them with `pip install "qascade[pennylane]"` or
`pip install "qascade[cirq]"`. Qascade builds the circuit with Qiskit as always and converts it
at the engine boundary, so the QCNN builders and the boosters do not change. Pass an engine as
the learner's `estimator`:

- `PennyLaneEngine(device)` runs the circuit on any PennyLane device, such as
  `qml.device("default.qubit")` or `qml.device("lightning.qubit", wires=n)`. A device with a
  finite number of shots gives estimates, and the engine then reports `exact=False`.
- `CirqEngine(simulator=None)` runs it on a Cirq simulator, by default `cirq.Simulator` in
  double precision. Any `cirq.SimulatesExpectationValues` works, for example `qsimcirq`'s
  simulator.

Gradients use the same batched parameter shift as the primitives engine, so the same gates are
needed (fixed gates and the Pauli rotations, with affine angles), and circuit-execution counts
are identical to the other engines. `max_batch_size` limits the parameter sets per call. Like an
Estimator, an engine is not pickled with a model: call `attach(estimator=...)` after loading.

<!-- docs-test: skip -->
```python
import pennylane as qml
from sklearn.datasets import make_regression
from qascade import QNNBoostRegressor, QNNRegressor
from qascade.execution import CirqEngine, PennyLaneEngine

X, y = make_regression(30, n_features=2, noise=0.1, random_state=0)
for engine in (PennyLaneEngine(qml.device("default.qubit")), CirqEngine()):
    learner = QNNRegressor(n_qubits=2, max_iter=3, estimator=engine)
    reg = QNNBoostRegressor(weak_learner=learner, n_estimators=2, random_state=0).fit(X, y)
    print(type(engine).__name__, reg.n_circuit_executions_)
```

### Writing the circuit in PennyLane or Cirq

`CircuitRegressor` takes a Qiskit circuit, and the functions in `qascade.interop` build one from
a circuit written in Cirq or PennyLane. They are explicit on purpose: the learner's parameters
stay plain Qiskit objects, so `clone`, `get_params` and pickling behave as for any other
`CircuitRegressor`. Each converter returns `(circuit, feature_parameters, weight_parameters)`,
so the result can be unpacked into the learner:

<!-- docs-test: skip -->
```python
import cirq
import pennylane as qml
import sympy
from qascade import CircuitRegressor
from qascade.interop import (
    from_cirq,
    from_pennylane,
    observable_from_cirq,
    observable_from_pennylane,
)

# Cirq: sympy symbols are the features and the weights.
a, b = cirq.LineQubit.range(2)
x, w0, w1 = sympy.symbols("x w0 w1")
circuit = cirq.Circuit(cirq.ry(x).on(a), cirq.CNOT(a, b), cirq.rx(w0).on(a), cirq.rz(w1).on(b))
observable = observable_from_cirq(cirq.Z(a) + cirq.Z(b), [a, b])
model = CircuitRegressor(*from_cirq(circuit, [x], [w0, w1]), observable, random_state=0)


# PennyLane: a function of a feature array x and a weight array w.
def qfunc(x, w):
    qml.RY(x[0], wires=0)
    qml.CNOT(wires=[0, 1])
    qml.RX(w[0], wires=0)
    qml.RZ(w[1], wires=1)


observable = observable_from_pennylane(qml.PauliZ(0) + qml.PauliZ(1), 2)
model = CircuitRegressor(*from_pennylane(qfunc, 2, 1, 2), observable, random_state=0)
```

The rules, in short:

- Every gate angle must be `a * p + b` in a single symbol (Cirq) or a single entry of `x` or `w`
  (PennyLane), so that parameter-shift gradients exist. A product such as `x * w`, a non-linear
  function, or measurements raise `NotSupportedError`. Compute products outside the circuit.
- Cirq: `rx ry rz`, the X/Y/Z/XX/YY/ZZ, CZ and CNOT power gates may carry symbols (a
  `PowGate` with exponent `t` is a rotation by `pi * t`); other gates without symbols
  (`H`, `S`, `T`, `CCX`, `cirq.MatrixGate`, ...) are converted exactly. Qubits map to Qiskit
  qubit indices in `sorted(circuit.all_qubits())` order, or in the order of the `qubits`
  argument.
- PennyLane: the function is traced with NumPy arrays (`n + 2` runs for `n` parameters) to find
  each angle's slope and offset. Gates `RX RY RZ PhaseShift IsingXX IsingYY IsingZZ` are direct;
  `Rot`, `CRX/CRY/CRZ` and templates (`AngleEmbedding`, `StronglyEntanglingLayers`,
  `BasicEntanglerLayers`) are expanded through their decompositions. The `n_wires` argument is a
  count or the list of wire labels; the `i`-th wire becomes Qiskit qubit `i`.
- Global phase is dropped, which cannot change an expectation value. Observables are converted
  to Qiskit's little-endian Pauli labels.

## Saving and loading

```python
import tempfile
from pathlib import Path

from qascade import QNNBoostClassifier, QNNRegressor, load_model
from sklearn.datasets import make_moons

X, y = make_moons(60, noise=0.2, random_state=0)
model = QNNBoostClassifier(
    weak_learner=QNNRegressor(max_iter=3), n_estimators=2, random_state=0
).fit(X, y)

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "model.qascade"
    model.save(path)  # or qascade.save_model(model, path)
    restored = load_model(path)
    print((restored.predict(X) == model.predict(X)).all())
```

A saved model is one zip file holding `manifest.json` (format version, the versions of
Qascade, Qiskit, scikit-learn, NumPy and Python that wrote it, class name and parameters) and
`model.joblib`. Backend objects (a learner's `estimator` and `pass_manager`) are never written, because a
backend connection is a shared resource. A loaded model uses the built-in simulator unless you
pass the backend again, either with `load_model(path, estimator=my_estimator)` or, for a model
that was pickled or loaded some other way, with `model.attach(estimator=my_estimator)`, which
attaches it to every fitted circuit learner. A mismatch in the Qascade
major or minor version on load gives a warning.

!!! warning "Only load files you trust"
    The model file contains a pickle. Loading it can execute arbitrary code. Never call
    `load_model` on a file from an untrusted source.

### Exporting a circuit to OpenQASM 3

`to_qasm3()` returns the fitted circuit of a `QNNRegressor` or `CircuitRegressor` as an OpenQASM 3
program, with the trained weights bound and the feature parameters left as `input float[64]`
declarations. The inputs are the values from `feature_parameter_values(X)`, which are the angles
after Qascade's input scaling (and after the derived-feature transform of the `"zz"` and `"iqp"`
maps), not raw features. The observable is `observable_`. The affine readout `a * <O> + b` is not
in the program, so apply it yourself, or use `predict`. Exporting needs nothing extra; loading the
program back into Qiskit with `qasm3.loads`, as below, needs Qiskit's OpenQASM 3 importer
(`pip install qiskit-qasm3-import`).

```python
from qiskit import qasm3
from qiskit.quantum_info import Statevector
from sklearn.datasets import make_moons

from qascade import QNNRegressor

X, y = make_moons(40, noise=0.2, random_state=0)
reg = QNNRegressor(n_qubits=4, max_iter=3, random_state=0).fit(X, y)

program = reg.to_qasm3()
print(program.splitlines()[2])  # input float[64] _x_0_;
circuit = qasm3.loads(program)
by_name = {p.name: p for p in circuit.parameters}

angles = reg.feature_parameter_values(X[:2])
for row in range(2):
    binding = {by_name[f"_x_{j}_"]: angles[row, j] for j in range(angles.shape[1])}
    state = Statevector(circuit.assign_parameters(binding))
    print(round(state.expectation_value(reg.observable_).real, 6))
```

The declared names are the circuit's parameter names with each character other than a letter,
digit or underscore replaced by `_`, and a leading `_` added. The feature `x[0]` of `QNNRegressor`
becomes `_x_0_`. Bind the inputs by name, because the declarations do not follow feature order.

## Early stopping

Set `n_iter_no_change` to an integer to hold out `validation_fraction` of the training rows
(stratified for classifiers). Boosting stops when the validation loss has not improved by
`tol` for that many stages, and the model keeps the stages up to the best one.

```python
from qascade import QNNBoostClassifier
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeRegressor

X, y = make_moons(200, noise=0.3, random_state=0)
model = QNNBoostClassifier(
    n_estimators=50,
    weak_learner=DecisionTreeRegressor(max_depth=1),
    n_iter_no_change=3,
    validation_fraction=0.2,
    random_state=0,
).fit(X, y)
print(model.n_estimators_, model.validation_score_.shape)
```

To validate on data of your own, pass `X_val` and `y_val` (and optionally
`sample_weight_val`) to `fit`, as in scikit-learn's histogram boosting. No internal split is
made then: all of `X` is used for training and `validation_fraction` is ignored. They need
`n_iter_no_change` to be set (otherwise `fit` raises a `ValueError`), and the classifier's
`y_val` may only contain labels of `y`. `class_weight` is not applied to a validation set you
pass. With `warm_start=True`, a later `fit` rescores the stages already fitted on the
validation set of that call, so `validation_score_` always refers to the latest one.

```python
from qascade import QNNBoostRegressor
from sklearn.datasets import make_regression
from sklearn.tree import DecisionTreeRegressor

X, y = make_regression(60, n_features=3, noise=1.0, random_state=0)
model = QNNBoostRegressor(
    n_estimators=10, weak_learner=DecisionTreeRegressor(max_depth=2), n_iter_no_change=3
).fit(X[:40], y[:40], X_val=X[40:], y_val=y[40:])
print(model.validation_score_.shape == (model.n_estimators_,))
```

## Monitoring, checkpoints and resuming

`fit` accepts a `monitor`, as scikit-learn's gradient boosting does. It is called as
`monitor(i, model, info)` after every stage, where `i` is the 0-based index of the stage just
fitted. `info` is a dict with stable keys: `stage` (stages so far), `train_loss`,
`validation_loss` (`None` without early stopping), `oob_improvement` (`None` unless
`subsample < 1`), `n_circuit_executions` and `elapsed_seconds`. Return a true value to stop
after that stage; the stages so far are kept. (scikit-learn passes `locals()` instead of a
documented dict.) Inside the monitor `model` is a valid fitted model of the stages so far, so
you can call `predict`, `staged_predict` or `save_model` on it.

`qascade.callbacks.Checkpoint(path, every=1)` is a monitor that saves the model after every
`every` stages. It writes to a temporary file and then renames it, so the checkpoint is never
half written. To resume, load it, turn on `warm_start` and fit again with the same data.

```python
from pathlib import Path

from qascade import QNNBoostRegressor, load_model
from qascade.callbacks import Checkpoint
from sklearn.datasets import make_regression
from sklearn.tree import DecisionTreeRegressor

X, y = make_regression(100, n_features=3, noise=5.0, random_state=0)
make = lambda n: QNNBoostRegressor(
    weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=n, subsample=0.8, random_state=0
)

checkpoint = Checkpoint("run.qascade", every=2)


def monitor(i, model, info):
    print(info["stage"], round(info["train_loss"], 1))
    return checkpoint(i, model, info) or info["stage"] >= 6  # stop on a condition


make(10).fit(X, y, monitor=monitor)

# Later, or after a crash: continue from the last checkpoint with the same data.
model = load_model("run.qascade")
model.set_params(warm_start=True, n_estimators=10)
model.fit(X, y)
print(model.n_estimators_, Path("run.qascade").exists())
```

A resumed fit gives exactly the same model as one uninterrupted fit: the same predictions,
`train_score_` and `n_circuit_executions_`, with subsampling and with early stopping, as long as
you pass the same `X`, `y` and `sample_weight` and the learner is deterministic given its seed.
With early stopping, the model inside a monitor (and so a checkpoint) holds every stage fitted
so far; the cut back to the best validation stage happens when `fit` ends. Resume from the
checkpoint (the early-stopping counter is rebuilt from the saved validation scores) and the
final model is the same. A quantum learner on a noisy backend is not deterministic, so there a
resumed fit is only reproducible up to that noise. For circuit learners, `n_circuit_executions_`
of a resumed fit is larger than that of one fit, because a warm start re-evaluates the earlier
circuits on the training rows and those executions count (see "Budgets"); the predictions and
`train_score_` are still identical.

Every message that `verbose` prints is also sent, always, to the `logging` logger
`qascade.boosting` at INFO level. Qascade only installs a `NullHandler`, so set up logging to
see them, for example `logging.basicConfig(level=logging.INFO)`.

## Reproducibility

With the built-in engine, results are deterministic given `random_state`. One entropy value is
fixed at the first `fit`, and each stage derives its own generator from it and its stage
index. As a consequence, results do not depend on `n_jobs`, and `warm_start=True` with a larger
`n_estimators` continues exactly as a single longer fit would have.

Qascade never seeds NumPy's global generator. On a sampling backend or real hardware, results
also depend on the backend's own randomness.

```python
import numpy as np
from qascade import QNNBoostClassifier, QNNRegressor
from sklearn.datasets import make_moons

X, y = make_moons(60, noise=0.2, random_state=0)
learner = QNNRegressor(max_iter=3)
short = QNNBoostClassifier(weak_learner=learner, n_estimators=2, warm_start=True, random_state=0)
short.fit(X, y)
short.set_params(n_estimators=4).fit(X, y)
direct = QNNBoostClassifier(weak_learner=learner, n_estimators=4, random_state=0).fit(X, y)
print(np.allclose(short.decision_function(X), direct.decision_function(X)))
```

## scikit-learn conventions

The boosters follow scikit-learn conventions and are checked with `check_estimator`. A few
checks cannot apply and are excused in `qascade.boosting.expected_failed_checks`: the
sample-weight equivalence check for either booster with a decision-tree weak learner (trees
break exact split ties by rounding, which differs between weighted and repeated residuals and
between platforms), and `check_class_weight_classifiers` for the classifier with a decision-tree
weak learner (a tree can grow leaves that hold only down-weighted rows, which the check prevents
for scikit-learn's own trees with `min_weight_fraction_leaf`). See the
[decision log](decisions.md) for details.
