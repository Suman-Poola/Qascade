# Tutorial: from simulation to IBM hardware

This tutorial moves a model from the built-in exact simulator to a noisy simulator of an IBM
device, and then shows the changes for real hardware. Everything that does not need an IBM
account runs here, on a *fake backend*: a snapshot of a real device's topology, gates and noise
that `qiskit_ibm_runtime.fake_provider` ships with. The parts that need an account are marked
as skipped by the documentation tests.

```bash
pip install --pre "qascade[aer,ibm]"
```

The data and model sizes are tiny so the examples are quick. A real run uses more rows, more
stages and a larger `max_iter`; the settings are given in prose.

## Why the engine changes

With `estimator=None` (the default) Qascade uses its own NumPy statevector simulator: exact,
noiseless and fast. Any Qiskit `BaseEstimatorV2` can replace it. Qascade then sends circuits to
the primitive and estimates gradients with the parameter-shift rule, which costs two extra
circuits per gate per sample. Primitives are therefore much slower, and the circuit-execution
count (see the [first tutorial](first-model.md)) is the quantity to plan with.

## Step 1: a noisy simulation with Aer

`EstimatorV2.from_backend` builds an Aer simulator with the noise model of a fake device.
Hardware needs circuits in the device's native gates (ISA circuits), so give the learner a
`pass_manager` that transpiles once, and a `precision`, the target error of each expectation
value. IBM Runtime turns `precision` into `ceil(1 / precision**2)` shots, so `precision=0.05`
means 400 shots per expectation value.

```python
import numpy as np
from qascade import QNNRegressor
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_ibm_runtime.fake_provider import FakeManilaV2
from sklearn.datasets import make_regression

backend = FakeManilaV2()  # 5 qubits; no account and no network needed
pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=0)
noisy = AerEstimator.from_backend(backend, options={"run_options": {"seed_simulator": 0}})

X, y = make_regression(8, n_features=2, noise=0.1, random_state=0)
common = {"n_qubits": 2, "max_iter": 2, "random_state": 0}
exact = QNNRegressor(**common).fit(X, y)
on_fake = QNNRegressor(**common, estimator=noisy, pass_manager=pm, precision=0.05).fit(X, y)

print("same cost:", exact.usage_ == on_fake.usage_)
print("largest prediction change from noise:", np.abs(on_fake.predict(X) - exact.predict(X)).max())
```

The two models cost the same number of hardware-equivalent executions, because the count does
not depend on the engine, but their predictions differ by device noise and shot noise.

## Step 2: a budget you cannot overrun

Hardware time costs money. `max_circuit_executions` is a hard cap: `n_circuit_executions_`
never exceeds it. Before each stage the booster splits what is left between the stage's
learners, and each learner stops inside its optimisation when its share is spent, keeping the
weights of its last completed iteration.

To size a budget, fit a small version on a fake backend and read `usage_.as_dict()`, then scale
by the number of rows, stages and iterations you intend to use.

```python
from qascade import QNNBoostRegressor

learner = QNNRegressor(
    n_qubits=2, max_iter=2, random_state=0, estimator=noisy, pass_manager=pm, precision=0.05
)
capped = QNNBoostRegressor(
    weak_learner=learner, n_estimators=4, max_circuit_executions=1_000, random_state=0
).fit(X, y)
print(capped.n_estimators_, "stages;", capped.n_circuit_executions_, "executions (cap 1000)")
print(capped.usage_.as_dict())
```

The cap counts hardware-equivalent executions, not shots or seconds. A model that stops early
because of the cap is still a valid model of the stages it finished.

## Step 3: checkpoints and resuming

Long fits can be interrupted. `qascade.callbacks.Checkpoint` saves the model after every stage
(or every `every` stages) through a temporary file, so the checkpoint is never half written.
To resume, load the file with the backend objects, since those are never saved, turn on
`warm_start` and fit again with the same data.

```python
from pathlib import Path

from qascade import load_model
from qascade.callbacks import Checkpoint

path = Path("run.qascade")
learner = QNNRegressor(
    n_qubits=2, max_iter=1, random_state=0, estimator=noisy, pass_manager=pm, precision=0.05
)
first = QNNBoostRegressor(weak_learner=learner, n_estimators=1, random_state=0)
first.fit(X, y, monitor=Checkpoint(path))

resumed = load_model(path, estimator=noisy, pass_manager=pm)
resumed.set_params(warm_start=True, n_estimators=2)
resumed.fit(X, y, monitor=Checkpoint(path))
print(resumed.n_estimators_, "stages after resuming")
```

On a noisy backend a resumed fit is reproducible only up to the noise. Resuming also re-evaluates
the earlier stages on the training rows, and those executions count towards
`n_circuit_executions_`.

## Step 4: sessions and batch mode

IBM Runtime groups jobs in two ways. A **session** suits iterative fitting, where each
optimiser step needs the last result. A **batch** suits independent jobs such as predicting many
rows. Qascade needs no special code: pass `EstimatorV2(mode=session)` or `EstimatorV2(mode=batch)`
from `qiskit_ibm_runtime` as the learner's `estimator`. Both work against a fake backend in
local testing mode, so you can rehearse the whole workflow without an account.

```python
from qiskit_ibm_runtime import Batch, EstimatorV2, Session

with Session(backend=backend) as session:
    learner = QNNRegressor(
        n_qubits=2,
        max_iter=1,
        random_state=0,
        precision=0.05,
        estimator=EstimatorV2(mode=session),
        pass_manager=pm,
    )
    model = QNNBoostRegressor(weak_learner=learner, n_estimators=1, random_state=0).fit(X, y)

with Batch(backend=backend) as batch:
    model.attach(estimator=EstimatorV2(mode=batch), pass_manager=pm)
    print(model.predict(X[:3]).round(1))
```

## Step 5: the real device

On a real device the only changes are how the backend is obtained and the size of the run.
You need an IBM Quantum Platform account and an API key saved once on your machine with
`QiskitRuntimeService.save_account(...)`; run that yourself in a Python session, and never put a
key or an instance name in a script or a notebook that you share. After that,
`QiskitRuntimeService()` reads the saved account.

<!-- docs-test: skip -->
```python
from pathlib import Path

from qascade import QNNBoostClassifier, QNNRegressor
from qascade.callbacks import Checkpoint
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService, Session
from sklearn.datasets import make_moons

service = QiskitRuntimeService()  # uses the account saved with save_account()
backend = service.least_busy(operational=True, simulator=False, min_num_qubits=4)
pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
X, y = make_moons(100, noise=0.2, random_state=0)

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
    model.fit(X, y, monitor=Checkpoint(Path("run.qascade")))
```

Before you launch:

1. Rehearse on a fake backend of the same device family and read `usage_.as_dict()` to estimate
   the cost.
2. Set `max_circuit_executions` and a `Checkpoint`; resume as in step 3, in a new session.
3. Keep `n_jobs` at `None` with a session, since several threads would submit to one session.
4. Use a `Batch` and `attach` for large prediction jobs.
5. Check your plan's usage allowance: `precision` maps to shots, and a smaller value costs more.

The [user guide](../user-guide.md#sessions-and-batch-mode) has the full list of practical notes.
