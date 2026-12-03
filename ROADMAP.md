# Roadmap

Qascade is at version 0.1.0rc1. This roadmap lists the work planned between now and version 1.0.
It is based on an audit of the code, tests, performance and project infrastructure, and a
comparison with the main quantum machine learning packages, made in December 2026. The
measurements and evidence are in the
[audit memo](https://github.com/Suman-Poola/Qascade/blob/main/memos/audit-v0.1.md).

These are plans, not promises: order and scope may change. To discuss an item or to help with
one, open an [issue](https://github.com/Suman-Poola/Qascade/issues).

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
  Qascade's simulator is NumPy. Model variety: one ansatz and one data encoding. Frameworks:
  Qiskit only. Documentation: no hosted site or tutorials yet.

The milestones below close these gaps, starting with what blocks users most.

## 0.1.0: finish the first release

- Fix double counting of `usage_` when several threads call `predict` on the same fitted
  learner.
- Give a clear error that names `validation_fraction` when early stopping cannot split the data
  (a class with one member, or very few rows).
- Host the documentation on Read the Docs, and point the README and package metadata at it.
- Mint a Zenodo DOI. Add it to `CITATION.cff` and to the README, together with badges for PyPI,
  Python versions, CI, documentation, licence and DOI.
- Fill in the GitHub repository description, website and topics.
- Run `examples/demo.py` and the user guide's code blocks in CI, so documented examples cannot
  silently break.

## 0.2: API clean-up and a faster NumPy engine

Breaking changes are cheapest before 1.0 freezes the API. Renamed parameters keep their old names
with a deprecation warning until 1.0.

- **One meaning per parameter name.**
  - The booster's `max_iter` sets the weak learner's optimiser iterations, not the number of
    stages.
  - The booster's `learning_rate` is the shrinkage, while on `QNNRegressor` it is Adam's step
    size.
  - Rename them, for example to `learner_max_iter`.
- **One way to configure the default learner.** The booster copies some `QNNRegressor`
  parameters, but not `observable`, `input_scaling`, `batch_size`, `initial_weights` or Adam's
  step size. Either forward all of them or replace the copies with a single mechanism.
- **No silently ignored settings.** A learner's `learning_rate` has no effect with optimisers
  other than Adam. Warn or raise instead.
- **`attach()` on the boosters,** so a loaded booster can be reconnected to an Estimator
  primitive in one call. Today each learner must be attached separately.
- **Optional input clipping.** With `"minmax"` scaling, values outside the training range fold
  back onto it, because rotation angles are periodic.
- **Separate training and prediction budgets.** Today, `predict` calls between `warm_start` fits
  count against `max_circuit_executions`.
- **Define the public API** that the 1.0 stability promise covers, and replace `Any` in public
  type hints with protocols for estimators, weak learners and optimisers.

Speed, without compiled code yet:

- **A benchmark suite** in `benchmarks/` measuring fit time and gradient time against qubits and
  samples, published in the documentation. Every later speed-up is measured against it.
- **Cache-friendly batch sizes.** At 8 qubits, simulating 64 samples at a time instead of all
  300 halved the gradient time.
- **Fuse fixed gates above 6 qubits.** Fuse runs of fixed gates as permutations with phases,
  without building dense matrices. This gives 1.5–2.2x at 8–10 qubits.
- **Batch collapse.** When data enters only before the trainable gates, as in the default QCNN,
  the gradient pass can run on at most 2^n vectors instead of one per sample.
  - Measured 3–14x for 300–1000 samples at 4–6 qubits.
  - It is slower on small batches, so it is used only when the batch is much larger than 2^n.
- ~~**Limit BLAS threads during `fit`**~~ with `threadpoolctl`. Dropped: implemented and measured
  in December 2026, it gave no gain, even with threaded multiclass fits (decision 44).
- **Smaller items:** scalar angles for trainable rotations, and fewer temporary arrays.

## 0.3: hardware runs and more models

Hardware:

- **Callbacks and logging.** A `callback` argument called after every stage, for progress,
  custom stopping rules and checkpoints. `verbose` output moves to the `logging` module.
- **Checkpoint and resume.** Save a checkpoint after each stage, and resume an interrupted fit.
- **Batching and sessions.** Expose `max_batch_size` (PUB chunking) on learners and boosters,
  and document IBM Runtime sessions and batch mode.
- **A hard budget.** Stop inside a stage once `max_circuit_executions` is reached, not only
  before a stage starts.
- **End-to-end tests** of learners and boosters on Aer noise models and fake IBM backends. Today
  these backends are tested at engine level only.
- **Profile the Estimator-primitive path.** Its parameter-shift gradients cost two circuits per
  rotation per sample.
- **Transpile once per fit.** Reuse the compiled and transpiled circuit across boosting stages.
  On the simulator, compiling is only 1–7% of a fit, but transpiling for a device repeats for
  every stage.

Models:

- **More circuits.** Data re-uploading (encoding repeated between trainable layers), ZZ and IQP
  feature maps, and a hardware-efficient ansatz.
  - Each is registered by name, so users can add their own.
  - Products of features, as in ZZ maps, are computed before the circuit, because the built-in
    simulator needs each angle to be affine in one parameter.
- **Cheaper multiclass.** One circuit read out with K observables per stage instead of K
  circuits, which needs about K times fewer circuit executions.
- **Losses:** quantile and Poisson.
- **Classifier options:** `class_weight`, and a user-supplied validation set for early stopping.
- **Optimisers:** learning-rate schedules, gradient clipping, and Rotosolve-style sequential
  minimisation, which needs no learning rate.

## 0.4: a Rust engine

Statevector simulation takes about 90% of fitting time: the forward pass, the observable and the
adjoint gradient. These are `_forward`, `_observe` and `_adjoint` in
`qascade/execution/_statevector.py`. These calculations move to Rust (decision 36). Everything
else stays in Python: circuit analysis and gate fusion, losses, optimisers and boosting.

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
  - A 20-stage fit with 8-qubit learners takes about 20 minutes on one core today, so it should
    take a few minutes.
- **Tooling.** PyO3 and rust-numpy bindings, built with maturin. CI builds wheels for Linux
  (x86_64, aarch64), macOS (arm64) and Windows (x86_64). One stable-ABI (abi3) wheel per
  platform covers Python 3.11–3.14.
- **The NumPy engine stays,** as a fallback where no compiled wheel exists, and as the reference
  implementation.
  - CI checks that both engines agree on values and gradients to about 1e-12 on random circuits,
    and report identical circuit counts.
  - One CI job forces the NumPy engine.
  - `StatevectorEngine` gains a choice of `"auto"`, `"numpy"` or `"rust"`.
- **Decide first,** and record the decision in `DECISIONS.md`: does the extension ship inside
  `qascade` or as a separate optional package? Either way, `pip install qascade` must keep
  working without a Rust toolchain.
  - Inside `qascade`, the build backend moves from hatchling to maturin, and installing from
    source on a platform without a wheel needs Rust.
  - A separate package, installed with an extra such as `qascade[rust]`, keeps `qascade` itself
    pure Python.

## 0.5: other frameworks

- **PennyLane and Cirq engines** behind the existing `ExpectationEngine` interface. They give
  access to those frameworks' simulators, such as Lightning and qsim, and to their devices.
  - Circuits are converted at the engine boundary, so the QCNN builder and the boosters do not
    change.
  - The flat circuit format designed for the Rust engine could serve as a framework-neutral
    format.
- **PennyLane and Cirq circuits in `CircuitRegressor`.**
- **OpenQASM 3 export** of a fitted learner's circuit.

## 1.0: freeze

- **Freeze the API.** Review it once more, including the name `estimator` for Qiskit primitives
  (decision 15). Then freeze it and document the deprecation policy.
- **Documentation:**
  - a versioned, hosted site;
  - tutorials: a first model, running on IBM hardware, custom circuits, and classical baselines;
  - a background page drawn from the design memo, an FAQ and the benchmark results;
  - an examples gallery, and an Examples section for every public method.
- **JOSS paper.** JOSS expects about six months of public development history, so the earliest
  submission is about mid-May 2027.

## Ongoing: project infrastructure

Not tied to a release:

- **CI:**
  - a nightly run;
  - a job with the lowest supported dependency versions;
  - link checking;
  - coverage upload with a badge;
  - actions pinned to commit SHAs.
- **Tests:** cover the remaining error paths in `boosting.py`, and either use the declared
  `slow` marker or remove it.
- **Community:** GitHub Discussions and `good first issue` labels, plus a short governance
  document once there is more than one maintainer.

## Under consideration, not planned for 1.0

- **Quantum kernel estimators** (fidelity kernels with SVR and SVC), as in Qiskit Machine
  Learning and sQUlearn. They would widen what Qascade covers, at the cost of focus on boosting.
- **A PyTorch or JAX bridge,** to use a learner as a layer in a larger model.
- **GPU simulation,** through the GPU devices of the PennyLane engine, or a CUDA kernel in the
  compiled engine.
- **Multi-output regression.**
