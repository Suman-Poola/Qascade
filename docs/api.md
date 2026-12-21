# API reference

## API stability

**What is public.** The names exported by `qascade` and the names in `__all__` of these
modules are public:

| Module | Public names |
|--------|--------------|
| `qascade` | `BudgetExceededError`, `CircuitRegressor`, `NotSupportedError`, `QNNBoostClassifier`, `QNNBoostRegressor`, `QNNRegressor`, `QascadeError`, `__version__`, `load_model`, `save_model` |
| `qascade.boosting` | `QNNBoostClassifier`, `QNNBoostRegressor`, `expected_failed_checks` |
| `qascade.callbacks` | `Checkpoint` |
| `qascade.learners` | `CircuitRegressor`, `QNNRegressor` |
| `qascade.circuits` | `PairwiseProducts`, `angle_feature_map`, `build_qcnn`, `conv_block`, `get_ansatz`, `get_feature_map`, `hardware_efficient_ansatz`, `iqp_feature_map`, `pool_block`, `qcnn_ansatz`, `readout_observable`, `register_ansatz`, `register_feature_map`, `zz_feature_map` |
| `qascade.losses` | `AbsoluteError`, `BaseLoss`, `CustomLoss`, `HuberLoss`, `LogLoss`, `MultinomialLoss`, `PoissonLoss`, `QuantileLoss`, `SquaredError`, `get_loss` |
| `qascade.optimizers` | `SPSA`, `Adam`, `BaseOptimizer`, `OptimizerResult`, `ScipyOptimizer`, `SequentialMinimizer`, `get_optimizer` |
| `qascade.execution` | `CirqEngine`, `CompiledCircuit`, `ExpectationEngine`, `PennyLaneEngine`, `PrimitiveEngine`, `ResourceUsage`, `StatevectorEngine`, `clear_transpile_cache`, `resolve_engine` |
| `qascade.interop` | `from_cirq`, `from_pennylane`, `observable_from_cirq`, `observable_from_pennylane` |
| `qascade.serialization` | `FORMAT_VERSION`, `load_model`, `save_model` |
| `qascade.exceptions` | `BudgetExceededError`, `NotSupportedError`, `QascadeError` |

Names and modules that start with an underscore are private, and so are attributes ending in
`_` that the reference pages do not document. Only names in an `__all__` are public: other names
a module happens to import (for example `clone` in `qascade.boosting`) are not. The protocols in
the private `qascade._typing` module only document what a parameter accepts.

**Before 1.0.** The API can change in any minor release. A parameter that is removed or renamed
keeps working for at least one minor release, with a `FutureWarning` that names the version it
was deprecated in, the version it will be removed in, and its replacement. Version 0.5 did this
for the boosters' circuit, optimiser and backend parameters (`n_qubits`, `depth`, `conv_reps`,
`share_weights`, `feature_map`, `ansatz`, `optimizer`, `max_iter`, `estimator`, `pass_manager`
and `precision`, which now belong to the weak learner) and for the learners' `learning_rate`.
They were removed in 1.0, after at least one release that showed their warnings; passing them
now raises a `TypeError`, and models saved with them by earlier versions still load.

**From 1.0.** Qascade follows [semantic versioning](https://semver.org/). Patch releases fix
bugs. Minor releases may add parameters, methods, optional features and engines, and may
deprecate things. Major releases may remove or rename public names, or change behaviour that
code can rely on.

**Deprecation policy.** A public parameter, method or class is removed only after at least one
minor release, and at least six months, in which using it raises a `FutureWarning` naming the
version it was deprecated in, the version it will be removed in, and the replacement. During
that time the old name keeps working, and passing both the old and the new name raises a
`ValueError`. Each deprecation is listed under "Deprecated" in the changelog.
[CONTRIBUTING.md](https://github.com/Suman-Poola/Qascade/blob/main/CONTRIBUTING.md) describes
how to write one.

**Not covered by these promises:** exact numerical results (a different floating-point order,
a bug fix or a faster algorithm may change them in the last digits), the exact wording of
warnings and error messages, loading saved models across versions (see below), and helpers for
testing such as `expected_failed_checks`, which follows scikit-learn's checks.

**Saved models.** `save_model` writes a zip file with `manifest.json` (the format version, the
versions of Qascade, Qiskit, scikit-learn, NumPy and Python, the class name and the parameters)
and `model.joblib` (a pickle of the model). What `load_model` checks:

- A file whose format version is not the one this Qascade reads (currently 1) is refused with a
  `QascadeError`.
- A file written by a different major or minor Qascade version gives a `UserWarning` that the
  model may not load or behave identically. A patch-version difference gives no warning.

Qascade does not promise that a model saved by one version loads, or predicts the same, in
another version. The format version is the only check that makes loading refuse a file. The
backend objects (`estimator` and `pass_manager`) are never saved; pass them to `load_model`.
Loading runs a pickle, so only load files from a source you trust.

## Boosted models

::: qascade.boosting
    options:
      members:
        - QNNBoostRegressor
        - QNNBoostClassifier
        - expected_failed_checks

## Weak learners

::: qascade.learners
    options:
      members:
        - QNNRegressor
        - CircuitRegressor

## Callbacks

::: qascade.callbacks

## Saving and loading

::: qascade.serialization
    options:
      members:
        - save_model
        - load_model
        - FORMAT_VERSION

## Losses

::: qascade.losses

## Optimisers

::: qascade.optimizers

## Circuits

::: qascade.circuits

## Execution engines

::: qascade.execution

## Circuits from other frameworks

::: qascade.interop

## Exceptions

::: qascade.exceptions
