# FAQ

## Which engine should I use?

Use the default (`estimator=None`), the built-in exact statevector simulator, for development
and for most experiments: it is fast and deterministic. Pass a Qiskit Estimator V2 primitive as
the learner's `estimator` when you need shot noise, a device noise model (Aer with a fake
backend), or real hardware. See [Engines and Qiskit
backends](user-guide.md#engines-and-qiskit-backends) and the
[hardware tutorial](tutorials/ibm-hardware.md).

## Why is fitting slow?

Training a circuit means many circuit evaluations: every optimiser iteration evaluates the loss
and its gradient on every training row, for every learner, in every stage. The cost grows with
`n_estimators`, `max_iter`, the number of rows and the qubit count (simulation cost doubles with
each qubit). To speed up a run: use fewer rows or `batch_size`, lower `max_iter`, use fewer
qubits, and try `n_jobs`. Use the built-in engine rather than a primitive, which needs
parameter-shift gradients, and install the optional Rust engine (see
[installation](installation.md#the-rust-engine)). In the [reference
benchmarks](benchmarks.md#reference-results) its circuit evaluations are 1.7 to 6.4 times
faster than NumPy on one core and up to about 20 times faster on twelve threads; whole fits gain
less, most for larger circuits and more rows. To check a pipeline quickly, use a classical `weak_learner` such as
`DecisionTreeRegressor(max_depth=1)`, which runs no circuits.

## How many qubits do I need? Must it equal the number of features?

No. A learner with `q` qubits encodes at most `q` features per rotation axis, and the booster
gives each stage a random subset of features no larger than that (`max_features`), so a problem
with many features does not need that many qubits. The default is four qubits. Any count of at
least two works. Each extra qubit doubles simulation cost.

## Is it reproducible? What does `random_state` do?

With the built-in engine, results are deterministic given `random_state`, and do not depend on
`n_jobs` or, with the Rust engine, on `num_threads`. The Rust and NumPy engines agree to
rounding error, so a model fitted with one can differ from one fitted with the other in the
last digits; pass `StatevectorEngine(backend="numpy")`, or set the environment variable
`QASCADE_STATEVECTOR_BACKEND=numpy`, to pin the engine. A warm-started fit with a larger `n_estimators` equals one longer fit. Qascade never
seeds NumPy's global generator. On a sampling backend or hardware, results also depend on the
backend's randomness (for Aer, set `seed_simulator` in its run options). See
[Reproducibility](user-guide.md#reproducibility).

## How are circuit executions counted?

In hardware-equivalent circuit executions: one per expectation value, plus two per shifted gate
occurrence per sample for each gradient, as the parameter-shift rule needs. The built-in
simulator reports the same number a device would need, so budgets are comparable across
engines. It is not a count of shots or of seconds. Read it from `model.n_circuit_executions_`
and `model.usage_`; cap it with `max_circuit_executions`. See [Budgets](user-guide.md#budgets).

## Does predicting cost executions too?

On hardware, yes: every prediction evaluates circuits. A learner's `usage_` keeps counting
during `predict`. The booster's `n_circuit_executions_` and `max_circuit_executions` cover what
happens inside `fit` only; your own `predict` calls between fits do not count against the budget.

## How do I run on IBM hardware?

Install the `ibm` extra, save your account once with
`QiskitRuntimeService.save_account(...)`, build a pass manager for the backend, and pass
`EstimatorV2(mode=session)` as the learner's `estimator`. Rehearse on a fake backend first and
set `max_circuit_executions` and a `Checkpoint`. The [hardware tutorial](tutorials/ibm-hardware.md)
walks through it. Never put an API token in code you share.

## Can I use PennyLane, Cirq or another framework?

Yes, both as execution engines and for writing the circuit. Install `qascade[pennylane]` or `qascade[cirq]` and pass
`estimator=PennyLaneEngine(qml.device("default.qubit"))` or `estimator=CirqEngine()` to a
learner. Qascade still builds the circuits in Qiskit and converts them at the engine boundary,
so the boosters and circuit builders do not change, and circuit-execution counts are the same as
with the other engines. See [PennyLane and Cirq
engines](user-guide.md#pennylane-and-cirq-engines). To write the circuit itself in Cirq or
PennyLane, convert it with `qascade.interop` and pass the result to `CircuitRegressor`, see
[Writing the circuit in PennyLane or Cirq](user-guide.md#writing-the-circuit-in-pennylane-or-cirq).

## Can I save a model and load it in a newer version?

Yes. `model.save(path)` and `qascade.load_model(path)` use a zip file with a manifest that
records the versions that wrote it. Loading warns when the Qascade major or minor version
differs, and it is best to reload a model with the version that saved it when exact predictions
matter. Backend objects (the estimator and pass manager) are not saved: pass them to
`load_model` or call `model.attach`. Registered ansatzes and feature maps are not saved either,
so run the same `register_*` calls before loading. The file contains a pickle, so only load
files you trust.

## Does it use a GPU?

No. The built-in simulator runs on the CPU, in NumPy or, with the optional Rust engine, in
Rust over all cores. With a primitive you can use any simulator that
provides an Estimator V2, including GPU-enabled Aer builds, but Qascade does not set that up for
you, and small circuits (the intended use) rarely benefit. GPU simulation is on the
[roadmap](roadmap.md) as future work.

## Does it beat classical gradient boosting?

Qascade does not claim that it does. On small tabular problems, classical boosting is usually
as accurate and far cheaper. Use a classical `weak_learner` and scikit-learn's boosting as
controls and report the circuit-execution cost, as in the
[baselines tutorial](tutorials/classical-baselines.md).

## Why does a booster reject `n_qubits` or `max_iter` with a `TypeError`?

Qascade 0.1 accepted `n_qubits`, `depth`, `max_iter` and similar settings directly on the
boosters. They moved to the weak learner in 0.5 and were removed from the boosters in 1.0: use
`weak_learner=QNNRegressor(n_qubits=..., ...)`. Likewise, `QNNRegressor(learning_rate=...)` is
now `learning_rate_init`. Models saved by earlier versions still load.

## Why does my gradient-based fit fail on a custom circuit?

Gradients need every trainable gate to be a Pauli rotation (`rx`, `ry`, `rz`, `p`, `rxx`,
`ryy`, `rzz`, `rzx`) with an angle that is affine in one parameter. The error message says which
gate is the problem. Decompose the gate, or use `optimizer="spsa"`, which needs no gradients;
see [custom circuits](tutorials/custom-circuits.md#gradient-free-optimisers).

## How do I cite Qascade?

Use the metadata in [`CITATION.cff`](https://github.com/Suman-Poola/Qascade/blob/main/CITATION.cff)
at the root of the repository; GitHub shows a "Cite this repository" button from it. It will be
updated with a release DOI when one exists.

## Where can I get help?

Open an issue on [GitHub](https://github.com/Suman-Poola/Qascade/issues) with a minimal example,
the output of `qascade.__version__`, and your Qiskit and scikit-learn versions. For security
problems, follow `SECURITY.md` in the repository instead. Contributions are described in
`CONTRIBUTING.md`.
