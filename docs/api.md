# API reference

## API stability

**What is public.** The names exported by `qascade` and the names in `__all__` of these
modules are public:

| Module | Public names |
|--------|--------------|
| `qascade` | `CircuitRegressor`, `QNNBoostClassifier`, `QNNBoostRegressor`, `QNNRegressor`, `__version__`, `load_model`, `save_model` |
| `qascade.boosting` | `QNNBoostClassifier`, `QNNBoostRegressor`, `expected_failed_checks` |
| `qascade.callbacks` | `Checkpoint` |
| `qascade.learners` | `CircuitRegressor`, `QNNRegressor` |
| `qascade.circuits` | `PairwiseProducts`, `angle_feature_map`, `build_qcnn`, `conv_block`, `get_ansatz`, `get_feature_map`, `hardware_efficient_ansatz`, `iqp_feature_map`, `pool_block`, `qcnn_ansatz`, `readout_observable`, `register_ansatz`, `register_feature_map`, `zz_feature_map` |
| `qascade.losses` | `AbsoluteError`, `BaseLoss`, `CustomLoss`, `HuberLoss`, `LogLoss`, `MultinomialLoss`, `PoissonLoss`, `QuantileLoss`, `SquaredError`, `get_loss` |
| `qascade.optimizers` | `SPSA`, `Adam`, `BaseOptimizer`, `OptimizerResult`, `ScipyOptimizer`, `get_optimizer` |
| `qascade.execution` | `CompiledCircuit`, `ExpectationEngine`, `PrimitiveEngine`, `ResourceUsage`, `StatevectorEngine`, `clear_transpile_cache`, `resolve_engine` |
| `qascade.serialization` | `FORMAT_VERSION`, `load_model`, `save_model` |
| `qascade.exceptions` | `BudgetExceededError`, `NotSupportedError`, `QascadeError` |

Names and modules that start with an underscore are private, and so are attributes ending in
`_` that the reference pages do not document.

**Before 1.0.** The API can change in any minor release. A parameter that is removed or renamed
keeps working for at least one minor release, with a `FutureWarning` that names the version it
was deprecated in, the version it will be removed in, and its replacement. Version 0.2 did this
for the boosters' QCNN parameters and for the learners' `learning_rate`; both are removed in 1.0.

**From 1.0.** Qascade follows [semantic versioning](https://semver.org/). Breaking changes come
only in a major release, and only after at least one minor release that warns about them.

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

## Exceptions

::: qascade.exceptions
