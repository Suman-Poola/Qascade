# Decision log

Each entry is one decision with a one-line rationale. Newest entries go at the bottom.

| # | Date | Decision | Rationale |
|---|------|----------|-----------|
| 1 | 2026-11-16 | The package is named **Qascade** (PyPI and import name `qascade`). | Chosen by the maintainer; replaces the working name `boostqcnn`. Availability on PyPI is checked in the Phase 0 memo. |
| 2 | 2026-11-16 | All work lives in the public repository `Suman-Poola/Qascade`, pushed after each working step. | Maintainer's instruction; keeps history open and reviewable for JOSS. |
| 3 | 2026-11-16 | Work proceeds in phases with three approval checkpoints: after the novelty memo, before the real PyPI release, and before writing the paper. | Maintainer's instruction; nothing irreversible (PyPI name, paper claims) happens without sign-off. |
| 4 | 2026-11-16 | The novelty memo is written before any package code. | If the core idea is already published, the package scope and the paper's angle both change. |
| 5 | 2026-11-16 | The Phase 0 memo lives at `memos/phase0-novelty-memo.md`. | Keeps research memos separate from the future `docs/` site. |
| 6 | 2026-11-16 | Every citation is tagged as checked against a primary record or as reported by a survey only; the second kind is re-verified before it enters a paper. | The brief forbids invented references; a survey summary is not a primary source. |
| 7 | 2026-11-16 | The method is not called "QBoost" anywhere. | QBoost is an established, different algorithm (Neven et al., arXiv:0811.0416). |
| 8 | 2026-11-16 | Paper angle: a training-method study with no quantum-advantage claim; the classical surrogate and a jointly trained sum of circuits are mandatory baselines. | Approved by the maintainer after the Phase 0 memo; these are the objections an expert reviewer raises first. |
| 9 | 2026-11-16 | Licence: Apache-2.0. | Same as Qiskit and scikit-learn-adjacent projects; includes an explicit patent grant. |
| 10 | 2026-11-16 | Supported Python: 3.11 to 3.14. | 3.10 reached end of life in October 2026 and scikit-learn 1.9 requires 3.11. |
| 11 | 2026-11-16 | Required dependencies are only NumPy, SciPy, scikit-learn, joblib and Qiskit; Aer and IBM Runtime are optional extras. | Keeps installation light and avoids depending on libraries whose maintenance status is uncertain. |
| 12 | 2026-11-16 | Code is written against `qiskit.primitives.BaseEstimatorV2`, never against a concrete Aer or IBM class. | IBM Runtime deprecated and replaced its concrete primitive classes in 0.50 to 0.52; the abstract interface is the stable contract. |
| 13 | 2026-11-16 | Gradients are implemented in the package (parameter shift on primitives, adjoint method in the built-in simulator). | Core Qiskit has no gradient module, and qiskit-machine-learning is not a dependency. |
| 14 | 2026-11-16 | The default engine is a built-in NumPy statevector simulator; passing any V2 Estimator switches to Qiskit primitives. | Parameter-shift through a primitive costs two circuits per gate per sample, too slow for development and for sklearn's estimator checks; both engines are tested against each other. |
| 15 | 2026-11-16 | The booster's weak-learner argument is `weak_learner`; `estimator` always means a Qiskit Estimator primitive. | "Estimator" means different things in scikit-learn and Qiskit; one meaning per name avoids confusion. |
| 16 | 2026-11-16 | Any scikit-learn regressor can be the weak learner, including classical ones. | Makes the booster testable without quantum code and gives users a like-for-like classical control. |
| 17 | 2026-11-16 | Each stage trains on a random feature subset no larger than the learner's qubit capacity. | Lets few-qubit learners handle many-feature data without a mandatory PCA step, and yields feature importances. |
| 18 | 2026-11-16 | Circuit cost is reported in hardware-equivalent circuit executions, defined identically for both engines. | The paper's matched-budget comparisons need one backend-independent unit. |
| 19 | 2026-11-16 | The corrective step re-optimises stage weights only, on cached learner outputs. | It answers the known weakness of greedy boosting at zero quantum cost; re-training circuit parameters jointly would multiply circuit executions. |
| 20 | 2026-11-16 | Cloning an estimator shares the Qiskit primitive by reference; saving a model never writes it. | A backend connection is a shared resource that may not be copyable or serialisable. |
| 21 | 2026-11-16 | Build backend is hatchling with the version in `src/qascade/_version.py`. | Simple, standard, and has no dependency on git tags at build time. |
| 22 | 2026-11-16 | The development environment uses Python 3.11, the oldest supported version. | Catches use of newer-only syntax and APIs before CI does. |
| 23 | 2026-11-16 | The pooling block has two parameters, not the customary three. | The third (an `rz` on the discarded qubit) provably cannot change the readout, and each parameter costs two circuit executions per sample. |
| 24 | 2026-11-30 | Circuit learners drop zero-weight rows before scaling and training. | They cost no circuit executions, do not stretch the minmax range, and make integer weights equal repeated rows. |
| 25 | 2026-11-30 | A learner's `usage_` keeps counting during `predict`. | The booster's predictions on training and validation rows also run circuits on hardware, so the budget must include them. |
| 26 | 2026-11-30 | Default initial weights are uniform on [-pi, pi); mini-batches are redrawn once per optimiser iteration. | Covers the full rotation period; SPSA's two evaluations in one iteration then see the same rows. |
| 27 | 2026-11-30 | `max_iter=0` fits only the affine readout at the initial weights. | A useful random-features baseline at zero training cost. |
| 28 | 2026-11-30 | A pickled learner raises `QascadeError` on `predict` until `attach()` is called; `attach()` with no estimator selects the built-in simulator. | Backends are never serialised (decision 20), and silently switching backend would hide a configuration error. |
| 29 | 2026-11-30 | The booster requires `n_qubits >= 2` and `conv_reps >= 1`. | The QCNN ansatz cannot be built with fewer; failing at parameter validation gives a clearer error than failing inside the circuit builder. |
| 30 | 2026-11-30 | `check_sample_weight_equivalence_on_dense_data` is excused for the regressor with a decision-tree weak learner, and `check_non_transformer_estimators_n_iter` for both boosters. | Trees break exact split ties by floating-point rounding, which differs between weighted and repeated non-integer residuals; `max_iter` configures the default learner's optimiser, and the stage count is `n_estimators_`. |
| 31 | 2026-11-30 | `max_circuit_executions=0` gives a zero-stage model that predicts the weighted baseline. | Consistent with "stop before starting a stage once the budget is reached"; no special case. |
| 32 | 2026-11-30 | Saving uses a zip of `manifest.json` plus `model.joblib`; a qascade major/minor mismatch on load warns, a patch mismatch does not. | Inspectable metadata without unpickling; patch releases do not change stored state. |
| 33 | 2026-11-30 | Public estimators are renamed `QNNBoostRegressor`, `QNNBoostClassifier` and `QNNRegressor` (`CircuitRegressor` unchanged), with no aliases for the old names. | Maintainer's choice: shorter names in standard CapWords; nothing has been released, so no compatibility shims are needed. Historical memos keep the old names. |
| 34 | 2026-11-30 | README links are absolute GitHub URLs, and the documentation URL points to the `docs/` folder until a hosted site exists. | The README is also the PyPI project page, where relative links and images break, and an upload's metadata cannot be edited afterwards. |
| 35 | 2026-12-02 | The statevector forward pass, observable and adjoint gradient will move to a C++ engine (nanobind, scikit-build-core, cibuildwheel); the NumPy engine stays as fallback and reference. | They take about 90% of fitting time (`memos/audit-v0.1.md`); the NumPy engine keeps `pip install` working without a compiler and is the oracle the C++ engine is tested against. |
