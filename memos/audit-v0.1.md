# Audit of Qascade 0.1.0rc1

Date: 2026-12-02. Purpose: find what Qascade needs to stand next to the leading quantum machine
learning packages, as input to [`ROADMAP.md`](../ROADMAP.md).

## 1. Summary

- **The code is in good shape.** 796 tests pass, line and branch coverage is 99%, and the only
  confirmed bugs are minor (section 5.4).
- **The niche is open.** No other maintained package found offers gradient boosting of quantum
  learners with a scikit-learn API (section 3; this agrees with section 6 of the Phase 0 memo).
- **The largest gap is speed.** The simulator is NumPy; PennyLane Lightning, Qulacs and qsim are
  compiled C++. About 90% of fitting time is statevector simulation, which makes it the part to
  move to C++. A 20-stage fit with 8-qubit learners takes about 20 minutes on one core
  (section 4).
- **Next gaps:** model variety (one ansatz, one encoding), long hardware runs (no callbacks,
  checkpoints or hard budget), frameworks other than Qiskit, and documentation (no hosted site
  or tutorials).
- **API names to fix before a 1.0 freeze:** the booster's `max_iter` and `learning_rate`, and the
  partial forwarding of learner parameters (section 5.3).

## 2. How this audit was done

Five subagents ran in parallel: three Sonnet (competitor survey; performance profiling; ML
features, API and bugs) and two Haiku (project infrastructure; test and docstring coverage).
They read the repository but did not change it. Their reports were reviewed and the claims below
were re-checked, using the same tags as the Phase 0 memo:

- **[A]** = checked directly for this memo: PyPI JSON API, the code, or a benchmark re-run on an
  otherwise idle machine.
- **[S]** = reported by a subagent with a source or a script, not re-checked.

Benchmarks use the default QCNN with the angle feature map, one BLAS thread
(`OPENBLAS_NUM_THREADS=1`), Python 3.11, NumPy 2.4.6, Qiskit 2.6.2, Windows 11 on a 12-core
machine. Timings vary by up to about 2x between runs, so treat them as indicative. The scripts
were kept outside the repository.

## 3. Other packages

Versions and release dates are from the PyPI JSON API on 2026-12-02 [A]; the other columns are
[S] unless noted.

| Package | Version (date) | Simulator core | Wheels | scikit-learn estimators | Boosting |
|---|---|---|---|---|---|
| PennyLane | 0.45.1 (2026-06-26) | C++ in `pennylane-lightning` 0.45.0: OpenMP/SIMD, Kokkos, CUDA | Lightning: Linux x86_64/aarch64, macOS arm64, Windows [A] | No | No |
| Qiskit Machine Learning | 0.9.1 (2026-08-19) | Pure Python (uses Qiskit primitives) | Pure Python [A] | No (Phase 0 memo); QSVC/QSVR kernel models | No |
| sQUlearn | 0.12.0 (2026-10-26) | Pure Python; runs on PennyLane, Qiskit or Qulacs | Pure Python [A] | Yes | No |
| TensorFlow Quantum | 0.7.6 (2026-02-18) | C++ TensorFlow ops on qsim | Linux x86_64 only [A] | No | No |
| TorchQuantum | 0.1.8 (2024-02-21) | PyTorch | Pure Python [A] | No | No |
| Qulacs | 0.6.14 (2026-07-29) | C++ with OpenMP/SIMD, optional CUDA | Linux, macOS, Windows [A] | No | No |
| qsimcirq | 0.22.1 (2026-08-31) | C++ with SIMD, OpenMP, CUDA | Linux x86_64, macOS arm64, Windows [A] | No | No |
| TensorCircuit-NG | 1.11.0 (2026-11-25) | JAX, TensorFlow or PyTorch | Pure Python [A] | No | No |
| Qadence | 1.11.5 (2025-06-04) | PyTorch or JAX | Pure Python [A] | No | No |

- TorchQuantum has had no release for 33 months [A]; the Qadence README says it is no longer
  actively maintained [S].
- **Compiled acceleration in practice [S].** Lightning, qsim and Qulacs drive CMake with
  setuptools; qsim and Qulacs use pybind11, and Lightning's 0.45 metadata credits nanobind.
  qsim and Qulacs build wheels with cibuildwheel. None of them falls back to pure Python;
  PennyLane ships the compiled simulator as a separate package.
- **Recommended stack for Qascade [S, consistent with the projects above]:** nanobind (smaller
  binaries, faster builds, stable-ABI wheels from Python 3.12), scikit-build-core with CMake,
  and cibuildwheel. Keep the NumPy engine as fallback and reference.
- **Where peers are ahead:** compiled and GPU simulation, autodiff integration (PennyLane with
  JAX and PyTorch), noise simulation (Qulacs, TensorCircuit-NG), quantum kernels (Qiskit
  Machine Learning, sQUlearn), hosted docs with many tutorials, and published papers.
- **Where Qascade is ahead:** loss-driven boosting, staged prediction and early stopping,
  scikit-learn estimator checks in the test suite, and budgets in hardware-equivalent circuit
  executions.

## 4. Performance

### 4.1 Where the time goes

`QNNBoostRegressor`, 300 samples, 4 features, 3 stages, 4 qubits, under cProfile: 12.0 s, of
which 10.8 s is in `StatevectorCompiledCircuit._adjoint` (`execution/_statevector.py:326`)
[A]. Rotation steps (`_statevector.py:146`) take half the total and fused fixed-gate steps
(`:86`) another 14%. Losses, optimisers, the corrective step and the boosting loop take under
10%. Compiling a circuit costs 10 to 55 ms per stage [S].

Gradient of the readout over the trainable weights (`value_and_gradient`) [A]:

| Qubits | Weights | Steps | Batch 32 | Batch 300 |
|---|---|---|---|---|
| 4 | 10 | 41 | 3 ms | 9 ms |
| 6 | 15 | 76 | 10 ms | 20–60 ms |
| 8 | 15 | 147 | 61 ms | 0.75–1.0 s |
| 10 | 20 | 207 | 0.49 s | 6.2 s |

- An 8-qubit `QNNRegressor` on 300 samples takes about 1.2 s per Adam iteration [A]. With the
  default 50 iterations that is about a minute per stage, so 20 stages take about 20 minutes.
- At 4 qubits, a stage costs about 0.15 s plus 1.4 ms per sample [S].
- Cost grows faster than 2^n between 6 and 8 qubits because fusion of fixed gates stops above
  6 qubits (`_DENSE_MAX_QUBITS`, `_statevector.py:33`), which doubles the number of steps, and
  because the state arrays no longer fit in cache.
- `n_jobs` only runs the K learners of a multiclass stage in parallel [A]; stages are sequential.

### 4.2 Speed-ups without compiled code

| Change | Measured effect | Notes |
|---|---|---|
| Cache-friendly automatic batch size | 8 qubits, 300 samples: 754 ms to 387 ms with chunks of 64 [A] | `_AUTO_AMPLITUDES` (`_statevector.py:26`) currently puts all 300 samples in one chunk |
| Fuse runs of fixed gates above 6 qubits | 1.5x at 8 and 10 qubits [A]; 2.2x under load [S]; gradients agree to 4e-15 | Measured by raising `_DENSE_MAX_QUBITS`; the real change should fuse permutation-and-phase gates without building a dense 2^n x 2^n matrix |
| Batch collapse | 4 qubits: 3.2x (300 samples), 7.5x (1000); 6 qubits: 4.1x, 14.2x; 8 qubits: 3.8x (1000) [A]; gradients agree to 8e-16 | Slower when the batch is small (6 qubits, 32 samples: 0.6x; 8 qubits, 300: 0.9x), so dispatch on batch size versus 2^n |
| Limit BLAS threads in `fit` (`threadpoolctl`) | 6.6x in one measurement on a busy machine, about 1.2x idle [S] | `threadpoolctl` is already installed with scikit-learn |
| Scalar angles for trainable rotations, fewer temporaries, reuse of compiled circuits | 1.3–2x for the slice-based rotation, 3–15% for caching (estimates) [S] | |

**Batch collapse.** In the default QCNN, data enters only through the feature map, before any
trainable gate. The learner needs only the loss-weighted gradient
`sum_i g_i d<O>_i/dtheta` (`learners.py:221`), which equals the gradient of
`Tr(U(theta)^dagger O U(theta) rho)` with `rho = sum_i g_i |psi_i><psi_i|`. `rho` has rank at most
2^n, so the adjoint pass can run on its eigenvectors instead of on every sample. This needs an
engine method that takes the weights `g` (the current one returns the full per-sample Jacobian,
`_base.py:163`), and it does not apply to circuits that re-upload data between trainable layers.

### 4.3 What to move to C++

- **Move:** `_forward`, `_observe` and `_adjoint` (`_statevector.py:288–359`), about 90% of
  fitting time. A C++ loop per sample keeps an 8-qubit state (4 KiB) in L1 cache and avoids one
  Python call and one full memory pass per gate; samples are independent, so OpenMP threads can
  run over them.
- **Keep in Python:** circuit analysis and fusion (once per stage; they produce the gate list),
  losses, optimisers and boosting.
- **Interface:** the compiled circuit as flat arrays (gate codes, qubits, parameter columns,
  slopes, offsets, small matrices) and the observable as Pauli terms. Entry points:
  `expectation(values)`, `value_and_gradient(values, wrt)` and a weighted-gradient variant.
- **Expected speed-up (estimate) [S]:** 3–5x at 4 qubits and 10–30x at 6–8 qubits on one thread,
  plus up to 4–10x from threads over samples.
- **Alternatives considered:** Aer has no adjoint gradient, so it is only a reference. Wrapping
  PennyLane Lightning or Qulacs adds a large dependency and a circuit translation. Numba avoids a
  build system but adds JIT warm-up and a heavy dependency. Own C++ is the smallest dependency
  and matches the existing usage accounting.
- **Risks:** the build backend moves from hatchling to scikit-build-core, which changes the
  release workflow; macOS wheels must bundle an OpenMP runtime; OpenMP threads can clash with
  BLAS threads; two engines differ at the 1e-12 level; compiled code raises the bar for
  contributors.

## 5. Features, API and bugs

### 5.1 Boosting features

Present [S, spot-checked A]: early stopping (`validation_fraction`, `n_iter_no_change`, stratified
for classifiers), `staged_predict` and `staged_predict_proba`, `warm_start`, binary and
multinomial classification, `feature_importances_`, `sample_weight`, subsampling with
`oob_improvement_`, `decision_function`, squared, absolute, Huber, logistic, multinomial and
custom losses.

Missing and worth adding [S]: a `callback` after each stage, `logging` instead of `print`,
quantile and Poisson losses, `class_weight`, a user-supplied validation set. Not worth adding:
`partial_fit`, monotonic constraints, sparse input, NaN handling.

### 5.2 Quantum models

- One ansatz (`"qcnn"`) and one feature map (`"angle"`), with a closed name registry; other
  circuits only through a callable or `CircuitRegressor` [S]. Data is encoded once, so a single
  learner is a low-frequency function of each feature; boosting compensates by adding learners.
- Missing [S]: data re-uploading, ZZ and IQP feature maps, a hardware-efficient ansatz. ZZ
  angles are products of two features, which `StatevectorEngine` does not accept (angles must be
  `a * p + b` in one parameter, `_statevector.py:366`), so the products must be computed as
  extra inputs before the circuit.
- Multiclass trains K learners per stage, which costs K times the circuits; one circuit with K
  readout observables would be about K times cheaper [S].
- Hardware: `pass_manager`, ISA circuits and PUB chunking exist in `PrimitiveEngine`, but
  learners and boosters do not expose `max_batch_size`, and there are no callbacks, checkpoints,
  session or batch-mode guidance, or hard budget inside a stage [S].
- Aer and fake-backend tests exist at engine level (`tests/test_execution_primitive.py:393–425`),
  not for learners or boosters [A].
- With `input_scaling="minmax"`, features map to `[0, pi]` on the training rows
  (`learners.py:574`) [A]. Rotations are periodic, so values outside the training range fold
  back onto it [S].
- Peers offer quantum kernels, PyTorch or JAX layers, and noise simulation; Qascade offers none
  of these itself [S].

### 5.3 API issues to settle before 1.0

1. The booster's `max_iter` sets the weak learner's optimiser iterations, not the number of
   stages (`boosting.py:261`); scikit-learn users will read it as the latter [A].
2. The booster's `learning_rate` is shrinkage (`boosting.py:250`); `QNNRegressor.learning_rate`
   is Adam's step size, which the booster cannot set except through an optimiser instance [A].
3. The default learner is built from some booster parameters (`boosting.py:338–350`), but not
   `observable`, `input_scaling`, `batch_size`, `initial_weights` or `learning_rate`. When
   `weak_learner` is given, these booster parameters are ignored, as documented
   (`boosting.py:863–866`) [A].
4. A learner's `learning_rate` is silently ignored for optimisers other than Adam
   (`learners.py:367`) [A].
5. `attach()` exists only on learners (`learners.py:322`); a loaded booster that used an
   Estimator primitive must reattach each learner [A].
6. Public type hints are mostly `Any` for estimators, weak learners and optimisers [S].
7. The name `estimator` for a Qiskit primitive differs from scikit-learn's meaning; decision 15
   chose it deliberately, and it should be confirmed before the freeze [S].

### 5.4 Bugs

Confirmed:

- **B1.** Concurrent `predict` calls on one fitted learner over-count `usage_`: `_outputs` reads
  the shared `compiled.usage` before and after the call (`learners.py:412–414`) [A by reading;
  repro S: 40 threaded calls counted 85800 instead of 12000]. Boosters give each learner to one
  thread, so only user code that shares a learner across threads is affected.
- **B2.** `predict` calls made between `warm_start` fits count against `max_circuit_executions`,
  because the budget sums live learner usage (`boosting.py:425`) and learners keep counting
  during `predict` (decision 25) [A by reading; repro S]. Consistent with decision 25, but
  training and prediction budgets should be separable.
- **B3.** Early stopping with a one-member class or very few rows fails inside
  `train_test_split` with scikit-learn's message and no mention of `validation_fraction`
  (`boosting.py:417`) [S].

Not confirmed: Huber's adaptive delta changes between stages, so validation scores are not
strictly comparable; the budget is checked only before a stage starts, so one stage can overshoot
it (documented); Adam's best-iterate choice is biased low under shot noise [S].

## 6. Tests and documentation

- **Tests [A].** 796 passed, 9 skipped (scikit-learn checks that need pandas or
  `SCIPY_ARRAY_API`), 6 strict xfails (a 2-qubit learner is too weak for
  `check_regressors_train`). Coverage 99% of 2317 statements and 644 branches; all 24 missed
  lines are in `boosting.py` (error paths for bad weak-learner output, zero total weight, verbose
  messages, warm-start corner cases). The full run with coverage took 15 minutes on one process.
- **The `slow` marker is declared but unused** [A]. Nothing executes the user guide's code
  blocks, although the guide says every block runs [A].
- **Docstrings [S].** Every public name has one. Missing Examples sections: the boosters'
  `predict`, `predict_proba`, staged methods and `decision_function`, and the engines'
  `compile`. Missing Returns: the staged methods.
- **`examples/demo.py`** runs in about 53 s and writes its figure to `examples/` relative to the
  current directory [A]. It is not run in CI.

## 7. Project infrastructure

Present [S, spot-checked A]: CI on Linux, macOS and Windows for Python 3.11–3.14; ruff, strict
mypy and a 90% coverage gate; strict docs build; Trusted Publishing with provenance;
contributing guide, code of conduct, security policy, issue and pull request templates;
`CITATION.cff` and `.zenodo.json`.

Gaps:

| Gap | Evidence |
|---|---|
| Hosted docs | `qascade.readthedocs.io` returns 404 [A]; `mkdocs.yml` has no `site_url` |
| DOI | No Zenodo record yet; `CITATION.cff` has no `doi` or `date-released` [A] |
| README badges | None [S] |
| GitHub metadata | Description, homepage and topics are empty; Discussions are off [A] |
| CI | No nightly run, no lowest-dependency job, no link check, coverage not uploaded, actions pinned by tag (`pypa/gh-action-pypi-publish@release/v1` is a branch) [S] |
| Docs content | One user guide; no tutorials, gallery, FAQ, background page or versioned docs [S] |
| Packaging | `mkdocs-jupyter` in the docs extra is unused; a ruff rule names `benchmarks/**`, which does not exist yet [A] |
| JOSS | No `paper.md`; about six months of public history needed, so about mid-May 2027 at the earliest |

## 8. Findings rejected on review

- "Add a CI matrix, governance files and `CITATION.cff`": they already exist.
- "Tests use only `StatevectorEstimator`": Aer and fake IBM backends are tested at engine level.
- "The regressor's `n_jobs` docstring is wrong": a regressor stage has one learner, so the
  docstring is accurate.
- "A 20-stage 8-qubit fit takes 45 minutes": measured under load; about 20 minutes idle.
