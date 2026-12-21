# Roadmap

Qascade is at version 0.5.0. This roadmap lists the work planned between now and version 1.0.
It is based on an audit of the code, tests, performance and project infrastructure, and a
comparison with the main quantum machine learning packages, made in December 2026. The
measurements and evidence are in the
[audit memo](https://github.com/Suman-Poola/Qascade/blob/main/memos/audit-v0.1.md).

These are plans, not promises: order and scope may change. To discuss an item or to help with
one, open an [issue](https://github.com/Suman-Poola/Qascade/issues).

## Progress

Last updated in December 2026. Items marked **Done** are on the `main` branch; work done by 21 December 2026 shipped in
0.5.0, the rest ships in the next release; the [changelog](https://github.com/Suman-Poola/Qascade/blob/main/CHANGELOG.md)
lists them.

| Milestone | Status |
|-----------|--------|
| 0.1.0: finish the first release | Code done and released in 0.5.0 (there is no separate 0.1.0). Documentation hosting, the DOI and the repository details are still to do. |
| 0.2: API clean-up and a faster NumPy engine | Done; released in 0.5.0. |
| 0.3: hardware runs and more models | Done; released in 0.5.0. |
| 0.4: a Rust engine | In progress: the engine, CI and the wheel and release workflow are merged, and `qascade` 0.5.0 can use the engine; the first PyPI release of `qascade-rust` waits for the maintainer. |
| 0.5: other frameworks | Done; released in 0.5.0. |
| 1.0: freeze | API review, deprecation policy and documentation done; 0.5.0 ships the deprecation warnings, and the removal of the deprecated parameters is ready on a branch. Waiting on the hosted docs site and the maintainer's approval to release. JOSS paper from about mid-May 2027. |
| Project infrastructure | In progress. |

## What 1.0 means

- **A stable API.** From 1.0, a breaking change comes only in a major release, after at least one
  minor release with a deprecation warning.
- **Fast enough for real experiments.** A compiled Rust simulation engine, with prebuilt wheels
  for Linux, macOS and Windows.
- **Ready for long hardware runs.** Fits can be monitored, checkpointed, resumed and held to a
  hard budget.
- **Documented and citable.** A hosted, versioned documentation site with tutorials, and a
  paper in the Journal of Open Source Software (JOSS).

## Where Qascade stands

Compared with PennyLane, Qiskit Machine Learning, sQUlearn, TensorFlow Quantum, TorchQuantum and
Qulacs:

- **Distinctive.** We found no other maintained package that offers gradient boosting of
  quantum learners. Qascade also follows the scikit-learn API and passes scikit-learn's estimator
  checks, and it counts circuit cost in hardware-equivalent executions. Test coverage is 99%.
- **Behind.** Simulation speed: PennyLane Lightning, Qulacs and qsim are compiled C++, while
  Qascade's simulator is NumPy (faster since 0.2, but still interpreted). Model variety: one
  ansatz and one data encoding. Frameworks: Qiskit only. Documentation: no hosted site or
  tutorials yet.

The milestones below close these gaps, starting with what blocks users most.

## 0.1.0: finish the first release

- **Done.** Fix double counting of `usage_` when several threads call `predict` on the same
  fitted learner.
- **Done.** Give a clear error that names `validation_fraction` when early stopping cannot split
  the data (a class with one member, or very few rows).
- Host the documentation on Read the Docs, and point the README and package metadata at it.
- Mint a Zenodo DOI. Add it to `CITATION.cff` and to the README, together with badges for PyPI,
  Python versions, CI, documentation, licence and DOI. The PyPI, Python, CI and licence badges
  are done.
- Fill in the GitHub repository description, website and topics.
- **Done.** Run `examples/demo.py` and the code blocks of the README and user guide in CI, so
  documented examples cannot silently break.

## 0.2: API clean-up and a faster NumPy engine

Breaking changes are cheapest before 1.0 freezes the API. Renamed parameters keep their old names
with a deprecation warning until 1.0.

- **Done. One meaning per parameter name.** The booster's `max_iter` set the weak learner's
  optimiser iterations, not the number of stages, and its `learning_rate` is the shrinkage, while
  on `QNNRegressor` it was Adam's step size. Boosters now take only boosting parameters, and the
  learner's step size is `learning_rate_init` (decision 39).
- **Done. One way to configure the default learner.** The booster copied some `QNNRegressor`
  parameters but not others. Learner settings now go through
  `weak_learner=QNNRegressor(...)`; the old booster parameters warn until 1.0.
- **Done. No silently ignored settings.** `learning_rate_init` with an optimiser other than Adam
  now gives a warning.
- **Done. `attach()` on the boosters,** so a loaded booster can be reconnected to an Estimator
  primitive in one call.
- **Done. Optional input clipping** (`clip_inputs`). With `"minmax"` scaling, values outside the
  training range folded back onto it, because rotation angles are periodic.
- **Done. Separate training and prediction budgets.** `max_circuit_executions` counts only what
  `fit` spends, so `predict` calls between `warm_start` fits no longer use it up.
- **Done. Define the public API** that the 1.0 stability promise covers (see the API reference),
  and replace `Any` in public type hints with protocols and named types.

Speed, without compiled code yet:

- **Done. A benchmark suite** in `benchmarks/` measuring fit time and gradient time against
  qubits and samples, published in the documentation. Every later speed-up is measured against
  it.
- **Done. Cache-friendly batch sizes, gate fusion above 6 qubits, and one angle for a weight
  shared by every row.** Together: gradients about 3.5x faster at 8 and 10 qubits, and fits
  1.1–1.9x faster at 4 and 6 qubits (decision 45).
- **Done. Batch collapse.** When data enters only before the trainable gates, as in the default
  QCNN, the gradient pass runs on at most 2^n vectors instead of one per sample. It is used once
  there are at least four rows per amplitude. On top of the speed-ups above, fits are 1.3–2.3x
  faster at 4 and 6 qubits with 300–1000 rows (decision 49). The audit's 3–14x was measured
  against the slower engine.
- ~~**Limit BLAS threads during `fit`**~~ with `threadpoolctl`. Dropped: implemented and measured
  in December 2026, it gave no gain, even with threaded multiclass fits (decision 44).
- **Done. Smaller items:** fewer temporary arrays.

## 0.3: hardware runs and more models

Hardware:

- **Done. Callbacks and logging.** A `monitor` argument of `fit`, as in scikit-learn's
  gradient boosting, called after every stage, for progress, custom stopping rules and
  checkpoints. Progress messages also go to the `logging` module.
- **Done. Checkpoint and resume.** `qascade.callbacks.Checkpoint` saves after each stage, and a
  resumed fit gives the same model as an uninterrupted one.
- **Done. Batching and sessions.** `max_batch_size` (PUB chunking) is set on the
  `PrimitiveEngine` passed as `estimator`; the user guide covers IBM Runtime sessions and
  batch mode.
- **Done. A hard budget.** Stop inside a stage once `max_circuit_executions` is reached, not
  only before a stage starts. Costs are previewed before each call, so `n_circuit_executions_`
  never exceeds the budget with Qascade learners.
- **Done. End-to-end tests** of learners and boosters on Aer noise models, fake IBM backends
  and IBM Runtime local mode. Before, these backends were tested at engine level only.
- **Done. Profile the Estimator-primitive path.** Its parameter-shift gradients cost two
  circuits per rotation per sample. On Aer, 99.7% of a fit is inside the primitive, and all
  shifts already go into one PUB, so nothing changed.
- **Done. Transpile once per fit.** Reuse the compiled and transpiled circuit across boosting
  stages.
  On the simulator, compiling is only 1–7% of a fit, but transpiling for a device repeats for
  every stage.

Models:

- **Done. More circuits.** Data re-uploading (encoding repeated between trainable layers), ZZ and IQP
  feature maps, and a hardware-efficient ansatz.
  - Done: the hardware-efficient ansatz, re-uploading, the registry, and ZZ and IQP maps.
  - Each is registered by name, so users can add their own.
  - Products of features, as in ZZ maps, are computed before the circuit, because the built-in
    simulator needs each angle to be affine in one parameter.
- **Done. Cheaper multiclass.** One circuit read out with K observables per stage instead of K
  circuits, which needs about K times fewer circuit executions:
  `QNNBoostClassifier(multiclass="shared")`, opt-in because accuracy can be lower. Later: a
  K-1 variant that frees one readout qubit.
- **Done. Losses:** quantile and Poisson.
- **Done. Classifier options:** `class_weight`, and a user-supplied validation set for early stopping.
- **Done. Optimisers:** learning-rate schedules and gradient clipping for Adam, and
  Rotosolve-style sequential minimisation (`SequentialMinimizer`), which needs no learning
  rate.

## 0.4: a Rust engine

Statevector simulation takes about 90% of fitting time: the forward pass, the observable and the
adjoint gradient. These are `_forward`, `_observe` and `_adjoint` in
`qascade/execution/_statevector.py`. These calculations move to Rust (decision 36). Everything
else stays in Python: circuit analysis and gate fusion, losses, optimisers and boosting.

- **Done (decisions 80-82): the engine.** `qascade-rust` (`rust/`: PyO3 0.30 with abi3-py311,
  rust-numpy, Rayon) implements values, per-sample gradients, the loss-weighted gradient and the
  batch-collapse adjoint; `StatevectorEngine(backend=..., num_threads=...)` selects it. Rust and
  NumPy agree to about 1e-15 per evaluation, report identical circuit counts, and Rust results
  are bit-identical for any thread count. In the reference benchmarks (docs/benchmarks.md, a
  12-thread laptop on mains power) engine operations are 1.7-6.4x faster than NumPy on one
  thread (below the 10-30x estimated against 0.1.0rc1, since 0.2 already made the NumPy engine
  faster and the kernels are not yet vectorised) and 2-24x on all threads; small fits gain
  1.1-1.9x on one thread, larger ones more.
- **Interface.** Python still analyses and fuses the circuit. It then passes the circuit to Rust
  as flat arrays: gate codes, qubits, parameter columns, angle slopes and offsets, and small gate
  matrices. Rust returns expectation values, per-sample gradients, and the loss-weighted gradient
  that the learners use.
- **Parallelism.** Samples are independent, so Rayon threads run over samples.
  - Rayon is a plain Rust library, so no OpenMP runtime has to be bundled with the wheels.
  - A fixed summation order keeps results independent of the thread count.
  - A thread setting composes with `n_jobs`.
- **Expected gain, to be confirmed with the benchmark suite.**
  - Estimated 3–5x at 4 qubits and 10–30x at 6–8 qubits on one thread, before multithreading.
    These estimates were made against the 0.1.0rc1 engine and will be re-measured against the
    faster 0.2 engine before the work starts.
  - A 20-stage fit with 8-qubit learners took about 20 minutes on one core with 0.1.0rc1, so it
    should take a few minutes.
- **Next: kernel tuning** (SIMD, a structure-of-arrays layout, re-tuning the collapse
  threshold for Rust).
- **Done (decisions 85-86): CI and release workflow.** A Rust CI job (Linux and Windows) and
  `rust-wheels.yml`, which publishes on `rust-v*` tags. The first release needs a trusted
  publisher for `qascade-rust` on PyPI and the maintainer's approval.
- **Tooling.** PyO3 and rust-numpy bindings, built with maturin. CI builds wheels for Linux
  (x86_64, aarch64), macOS (arm64) and Windows (x86_64). One stable-ABI (abi3) wheel per
  platform covers Python 3.11–3.14.
- **The NumPy engine stays,** as a fallback where no compiled wheel exists, and as the reference
  implementation.
  - CI checks that both engines agree on values and gradients to about 1e-12 on random circuits,
    and report identical circuit counts.
  - One CI job forces the NumPy engine.
  - `StatevectorEngine` gains a choice of `"auto"`, `"numpy"` or `"rust"`.
- **Done. Packaging decided (decision 74):** the extension ships as a separate package,
  `qascade-rust`, installed with `pip install qascade[rust]`. `qascade` stays pure Python on
  hatchling, and `pip install qascade` keeps working without a Rust toolchain. The crate lives
  in this repository under `rust/`.

## 0.5: other frameworks

- **Done. PennyLane and Cirq engines** behind the existing `ExpectationEngine` interface:
  `PennyLaneEngine` and `CirqEngine`. They give
  access to those frameworks' simulators, such as Lightning and qsim, and to their devices.
  - Circuits are converted at the engine boundary, so the QCNN builder and the boosters do not
    change.
  - The flat circuit format designed for the Rust engine could serve as a framework-neutral
    format.
- **Done. PennyLane and Cirq circuits in `CircuitRegressor`,** through `qascade.interop`:
  `from_cirq` and `from_pennylane` return the Qiskit circuit and parameters, and
  `observable_from_cirq` and `observable_from_pennylane` the observable.
- **Done. OpenQASM 3 export** of a fitted learner's circuit: `to_qasm3()`, with
  `feature_parameter_values(X)` for the inputs and `observable_` for the observable.

## 1.0: freeze

- **Freeze the API.** Done: the review (decisions 75-76; `estimator` keeps its name) and the
  deprecation policy (docs/api.md, with a test that the documented public names match each
  module's `__all__`). The freeze takes effect when 1.0 is released, which also removes the parameters
  deprecated in 0.5 (decisions 76 and 87); 0.5.0 shipped their warnings, and the removal is
  ready on the branch `release/1.0-remove-deprecations`.
- **Documentation:**
  - a versioned, hosted site (the Read the Docs configuration is ready; the project still has
    to be imported on readthedocs.org);
  - done: tutorials (a first model, running on IBM hardware, custom circuits, and classical
    baselines), a background page drawn from the design memo, an FAQ, and an examples
    gallery with four scripts, all run by the documentation tests;
  - done: an Examples section for every public class, function and method, run as doctests
    with both engines.
- **JOSS paper.** JOSS expects about six months of public development history, so the earliest
  submission is about mid-May 2027.

## Ongoing: project infrastructure

Not tied to a release:

- **CI:**
  - done: a nightly run, a job with the lowest supported dependency versions, link checking,
    and actions pinned to commit SHAs;
  - coverage upload with a badge (needs a Codecov account).
- **Done. Tests:** cover the remaining error paths in `boosting.py` (now 99% covered), and use
  the declared `slow` marker (the documentation examples use it).
- **Community:** GitHub Discussions and `good first issue` labels, plus a short governance
  document once there is more than one maintainer.

## Under consideration, not planned for 1.0

- **Quantum kernel estimators** (fidelity kernels with SVR and SVC), as in Qiskit Machine
  Learning and sQUlearn. They would widen what Qascade covers, at the cost of focus on boosting.
- **A PyTorch or JAX bridge,** to use a learner as a layer in a larger model.
- **GPU simulation,** through the GPU devices of the PennyLane engine, or a CUDA kernel in the
  compiled engine.
- **Multi-output regression.**
