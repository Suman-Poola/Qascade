# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- The parameters deprecated in 0.5: the boosters' `n_qubits`, `depth`, `conv_reps`,
  `share_weights`, `feature_map`, `ansatz`, `optimizer`, `max_iter`, `estimator`,
  `pass_manager` and `precision` (use `weak_learner=QNNRegressor(...)`, or `attach()` for a
  backend after loading), and the `learning_rate` of `QNNRegressor` and `CircuitRegressor`
  (use `learning_rate_init`). Passing them raises `TypeError`. Models saved by earlier
  versions still load: a booster's learner settings become `weak_learner=QNNRegressor(...)`
  when it used the default learner, and a learner's `learning_rate` becomes
  `learning_rate_init`. `expected_failed_checks` no longer excuses
  `check_non_transformer_estimators_n_iter`, and excuses `check_class_weight_classifiers`
  only for the classifier with a decision-tree weak learner.

## [0.5.0] - 2026-12-21

The first release since 0.1.0rc1. It contains roadmap milestones 0.2 to 0.5, and it is the
release that ships the deprecation warnings: the deprecated parameters are removed in 1.0. The
optional Rust engine `qascade-rust` is not on PyPI yet, so the `rust` extra has to be built from
source (see the installation guide).

### Added

- `qascade.interop`: write the model circuit in Cirq or PennyLane. `from_cirq(circuit, feature_symbols,
  weight_symbols)` and `from_pennylane(qfunc, n_wires, feature_args, weight_args)` return the Qiskit
  circuit and parameters to pass to `CircuitRegressor`, and `observable_from_cirq` and
  `observable_from_pennylane` convert the observable. Angles must be affine in one parameter, so
  gradients keep working; templates such as `StronglyEntanglingLayers` are expanded.
- An optional Rust engine, the separate package `qascade-rust` (`pip install "qascade[rust]"`,
  source in `rust/`, PyO3 and Rayon, one abi3 wheel per platform for Python 3.11+).
  `StatevectorEngine(backend="auto")` uses it when it is installed and its interface version
  matches, and the NumPy engine otherwise; `backend="numpy"` and `backend="rust"` choose explicitly
  (`"rust"` raises an `ImportError` naming `pip install qascade[rust]` when it is missing), and the
  environment variable `QASCADE_STATEVECTOR_BACKEND` replaces `"auto"`. Results agree with NumPy to
  about 1e-12 and circuit counts are unchanged.
- CI for the Rust engine: a `Rust engine` job (`cargo fmt`, `clippy`, `cargo test`, the whole suite
  with Rust active, then the engine and learner tests with NumPy forced; Linux and Windows) and a
  `Rust wheels` workflow that builds and tests abi3 wheels for Linux (x86_64, aarch64), macOS
  (arm64) and Windows, plus an sdist, and publishes them on `rust-v*` tags through Trusted
  Publishing.
- `StatevectorEngine(num_threads=...)` sets the number of Rust threads over samples (default: all
  cores); results are bit-identical for every thread count. `compile(...).backend` and
  `repr(engine)` show the backend in use.
- `benchmarks/run.py --backend {numpy,rust,rust-all,all}` times the NumPy engine and Rust on one
  thread and on all cores, adds the weighted gradient and a single `QNNRegressor` fit, and prints
  speed-ups over NumPy.
- Every public class, function and method has a runnable Examples section in its docstring; `tests/test_doctests.py` runs them and fails when one is missing.
- `QascadeError`, `NotSupportedError` and `BudgetExceededError` are exported from `qascade`, and
  the API reference states the deprecation policy that applies from 1.0. A test keeps the
  reference's table of public names equal to each module's `__all__`.
- `to_qasm3()` exports a fitted `QNNRegressor` or `CircuitRegressor` circuit as an OpenQASM 3
  program with the trained weights bound (`feature_parameter_values(X)` gives the inputs,
  `observable_` the observable).
- Documentation for 1.0: four tutorials (a first model, running on IBM hardware, custom circuits,
  classical baselines), a background page, an FAQ and an examples gallery, with three new example
  scripts (staged scores with early stopping, a classifier against classical baselines, a fake
  IBM backend). The tutorial code runs in the documentation tests, and so do the example scripts.
- `PennyLaneEngine(device)` and `CirqEngine(simulator)` in `qascade.execution`: execution
  engines for PennyLane devices (`default.qubit`, `lightning.qubit`, ...) and Cirq simulators
  (`cirq.Simulator`, qsim), passed as a learner's `estimator`. Circuits are converted at the
  engine boundary, so the QCNN builder and the boosters do not change. Gradients use the same
  batched parameter shift as `PrimitiveEngine`, resource counts equal the other engines', and a
  PennyLane device with shots is reported as not exact. New extras: `qascade[pennylane]` and
  `qascade[cirq]`.
- `QNNBoostClassifier(multiclass="shared")`: for `K > 2` classes, one circuit per stage with
  shared weights, read out by `K` single-Z observables on `K` qubits, instead of `K` learners per
  stage, so a stage costs about `1/K` of the circuit executions. Accuracy can be lower than with
  the default `multiclass="independent"` (unchanged), slightly on iris and clearly on a harder
  4-class problem. It needs a `QNNRegressor` circuit with at least `K` readout qubits, for
  example `ansatz="hardware_efficient"`.
- Execution engines accept a list or tuple of observables: `compile(circuit, [O1, ..., OK])` gives a
  compiled circuit with `n_outputs = K` whose `expectation` returns `(n, K)`, `value_and_gradient`
  `(n, K)` and `(n, K, G)`, and `value_and_weighted_gradient` takes `(n, K)` row weights. Circuit
  executions are counted per qubit-wise-commuting measurement basis (`n_bases`), not per
  observable, so K single-qubit Z observables cost the same as one. Single-observable results
  and counts are unchanged.
- `max_circuit_executions` is now a hard budget for Qascade learners: the learners take the
  parameter themselves (a cap on one `fit`, readout included, with `budget_exhausted_`), and
  the boosters split the remaining budget between the learners of each stage, so
  `n_circuit_executions_` never exceeds it. Other weak learners are still checked only between
  stages. `CompiledCircuit.execution_cost` previews the executions a call would add. A
  positive budget too small for one stage now warns instead of silently giving a model with no
  stages.
- Transpiled circuits are cached, so boosting stages and refits that use the same pass manager
  transpile once (a 3-stage fit on a fake 5-qubit device transpiles once instead of three
  times). The cache holds 32 circuits; `qascade.execution.clear_transpile_cache()`
  empties it. Do not change a pass manager after passing it.
- The learners' `estimator` documentation shows how to limit the PUB size with
  `PrimitiveEngine(estimator, pass_manager=..., max_batch_size=n)`.
- Quantile and Poisson losses for `QNNBoostRegressor`: `QuantileLoss(alpha)` and
  `PoissonLoss` (log link: `predict` returns `exp` of the raw score), also as
  `loss="quantile"` and `loss="poisson"`. `BaseLoss.inverse_link` maps raw scores to
  predictions and is the identity for the other losses.
- `QNNBoostClassifier(class_weight=None | "balanced" | dict)`, as in scikit-learn.
- A user-supplied validation set for early stopping: `fit(..., X_val=, y_val=,
  sample_weight_val=)` on both boosters, as in scikit-learn's histogram gradient boosting.
- `SequentialMinimizer` (`optimizer="sequential"`, alias `"rotosolve"`), a gradient-free
  optimiser with no learning rate. For one weight at a time it reconstructs the loss from
  `2K + 1` evaluations and moves to its minimum. The learners set `frequency="auto"` from
  the circuit, which is exact when QCNN weights are shared across several rotations.
- ZZ and IQP feature maps (`zz_feature_map`, `iqp_feature_map`, names `"zz"` and `"iqp"`).
  The products of features are computed before the circuit, through a
  `metadata["feature_transform"]` hook (`PairwiseProducts`); the ZZ map matches Qiskit's.
- A user-guide section on IBM Runtime sessions and batch mode, with a local-mode example.
- A `monitor` argument of the boosters' `fit`, as in scikit-learn's gradient boosting. It is
  called after every stage with the stage index, the model and a dict of progress values
  (losses, circuit executions, elapsed time); returning a true value stops fitting. Inside
  the monitor the model is a valid fitted model of the stages so far.
- `qascade.callbacks.Checkpoint`, a monitor that saves the model every `every` stages
  without ever leaving a corrupt file. Loading a checkpoint and fitting again with
  `warm_start=True` gives the same model as an uninterrupted fit; for circuit learners,
  `n_circuit_executions_` also counts re-evaluating the loaded stages.
- The boosters send their progress messages to the `qascade.boosting` logger at INFO level,
  whatever `verbose` is. Qascade installs a `NullHandler` on the `qascade` logger.
- `qascade.circuits.hardware_efficient_ansatz`, also available as
  `QNNRegressor(ansatz="hardware_efficient")`: layers of rotations and CZ entanglers, read
  out as the mean of Z over all qubits.
- Data re-uploading: `QNNRegressor(reuploading=k)` applies the feature map before each of
  the first `k` blocks of the ansatz.
- `register_ansatz` and `register_feature_map`, so custom circuits can be used by name.
- `ROADMAP.md`: the work planned up to version 1.0, based on the audit in
  `memos/audit-v0.1.md`.
- Tests that run every Python code block in the README and the documentation, and a CI step
  that runs `examples/demo.py`.
- README badges for the PyPI version, Python versions, CI status and licence.
- `benchmarks/run.py`, which times the statevector engine and boosted fitting, with a
  documentation page and a manually triggered CI workflow.
- `QNNBoostRegressor.attach()` and `QNNBoostClassifier.attach()` reconnect every fitted
  circuit learner to a backend in one call, for example after loading a model.
- A `UserWarning` when `learning_rate_init` is set but the optimiser is not Adam, instead of
  ignoring it silently.
- End-to-end tests of learners and boosters on Aer (exact, sampled and with a fake device's
  noise model), on fake IBM backends with a pass manager, and in IBM Runtime local mode.
- `Adam` takes a learning-rate `schedule` (`"cosine"`, `"exponential"` with `decay`, or a
  callable) and `clip_norm` for gradient-norm clipping. The defaults are unchanged.
- `CompiledCircuit.value_and_weighted_gradient`, which returns the expectation values and a
  row-weighted sum of their gradients. Engines can compute it without the full Jacobian; the
  default uses `value_and_gradient`, so existing engines keep working.
- `clip_inputs` for `QNNRegressor` and `CircuitRegressor`: clip the scaled angles to
  `[0, pi]` at prediction time, so values outside the training range no longer fold back onto
  it. Off by default.

### Changed

- The minimum SciPy version is 1.14 (was 1.11), the first with COBYQA. The SciPy optimiser
  wrapper also handles SciPy's older callback convention (SLSQP before 1.17, COBYLA before
  1.14), which passes only the current point. A CI job now tests the lowest declared versions
  of every direct dependency.
- The boosters set their fitted attributes after every stage, so a fit that fails part way
  keeps the stages completed before the failure.
- A `warm_start` fit with early stopping continues the no-improvement count from the stored
  validation scores instead of starting it again from zero.
- Boosters take only boosting parameters. Configure the QCNN learner, its optimiser and its
  backend on the learner: `weak_learner=QNNRegressor(n_qubits=6, estimator=...)`. Grid
  search reaches these settings as `weak_learner__*`. Default models give identical results.
- `QNNRegressor` and `CircuitRegressor` take `learning_rate_init` (default `None`, Adam's
  0.1) instead of `learning_rate`, as in scikit-learn's `MLPRegressor`.
- The API reference states what is public, the stability rules before and after 1.0, and
  what saved models promise across versions; `CONTRIBUTING.md` explains how to deprecate a
  parameter.
- The built-in statevector simulator is faster. It simulates cache-sized batches of rows,
  fuses permutation-and-phase gates above 6 qubits, and uses one angle for a weight that
  every row shares. On the benchmark suite, gradients are about 3.5x faster at 8 and 10
  qubits and up to 1.9x at 4 and 6; fits are 1.1–1.9x faster at 4 and 6 qubits. Values and
  gradients agree with 0.1.0rc1 to about 1e-15; after training, predictions can differ in
  the eighth decimal place.
- Learner training is faster on large batches. When the data enters the circuit before every
  trainable gate, as in the default QCNN, the built-in simulator computes the training
  gradient on at most 2^n states instead of one per row ("batch collapse"), once there
  are at least four rows per amplitude. Measured: `QNNRegressor` fits 1.3x (4 qubits, 300
  rows) to 2.3x (6 qubits, 1000 rows) faster. Circuit-execution counts are unchanged.
- The benchmark suite uses one weight vector for every row, as in training.
- Public type hints name what they accept (weak learners, pass managers, Qiskit Estimator
  primitives, optimisers) instead of `Any`; `fit` and `attach` return `Self`. Runtime
  behaviour is unchanged.

### Deprecated

- The boosters' `n_qubits`, `depth`, `conv_reps`, `share_weights`, `feature_map`, `ansatz`,
  `optimizer`, `max_iter`, `estimator`, `pass_manager` and `precision`, and the learners'
  `learning_rate`. They still work, with a `FutureWarning`, and will be removed in 1.0.
  Combining a deprecated booster parameter with `weak_learner` now raises `ValueError`;
  before, it was silently ignored.

### Fixed

- The multinomial loss per sample no longer rounds to exactly 0 for margins above about 37.
- A booster's `attach()` (and `load_model(..., estimator=...)`) also attaches the
  `weak_learner` template, so a `warm_start` fit after loading no longer fails when the
  learner uses `precision`.
- A fitted learner's `usage_` no longer counts other threads' work when several threads call
  `predict` on it at once, and concurrent calls no longer lose updates to a compiled circuit's
  `usage`.
- Early stopping now explains a failed validation split in terms of `validation_fraction` and
  `n_iter_no_change`, instead of passing on scikit-learn's message.
- `examples/demo.py` writes its figure next to the script instead of relative to the current
  directory.
- `max_circuit_executions` and `n_circuit_executions_` count only the circuit executions spent
  inside `fit` calls, accumulated across `warm_start` fits, so `predict` calls between fits
  no longer use up the budget. Stages discarded by early stopping now count as spent.

## [0.1.0rc1] - 2026-12-01

### Added

- `QNNBoostRegressor` and `QNNBoostClassifier`: Friedman-style gradient boosting of
  small quantum convolutional neural networks with a scikit-learn API, including binary and
  multinomial classification, `staged_predict`, `feature_importances_` and early stopping.
- Loss functions: squared, absolute, Huber, logistic and multinomial losses, and `CustomLoss`
  for user-defined regression losses, each with a per-stage line search.
- Optimisers: Adam, SPSA and a SciPy wrapper (COBYLA, L-BFGS and others).
- QCNN circuits: angle feature maps and a QCNN ansatz with convolution and pooling blocks, for
  any number of qubits of at least two, plus `CircuitRegressor` and `QNNRegressor` weak
  learners for user-supplied or default circuits.
- Execution engines behind one interface: an exact built-in NumPy statevector simulator with
  adjoint gradients, and a primitives engine for any Qiskit `BaseEstimatorV2` with batched
  parameter-shift gradients, optional pass manager and precision.
- Circuit-execution budget accounting in hardware-equivalent units, and the
  `max_circuit_executions` stopping rule.
- Optional corrective step that re-optimises all stage weights on cached learner outputs at no
  circuit cost.
- Random feature subspaces per stage, so few-qubit learners can handle many-feature data.
- Any scikit-learn regressor as a weak learner.
- `save_model` and `load_model` (and `model.save`) for fitted models, with backends re-attached
  on load.
