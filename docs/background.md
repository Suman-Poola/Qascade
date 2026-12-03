# Background

This page explains what Qascade does, why it is built the way it is, and where its limits are.
It is drawn from the project's design memo; the [user guide](user-guide.md) covers how to use
each option and the [decision log](decisions.md) records the choices in detail.

## What the package does

Qascade is gradient boosting in which every weak learner is a small parameterised quantum
circuit. Boosting builds a model as a sum of simple learners, each fitted to what the earlier
ones got wrong. Qascade keeps that structure and replaces the usual decision tree with a
few-qubit circuit, by default a quantum convolutional neural network (QCNN). The estimators
follow the scikit-learn API, and the circuits run on a built-in exact simulator or on any
Qiskit Estimator V2 primitive, including noisy simulators and IBM hardware.

The motivation is practical. Today's devices have few qubits, noisy gates and expensive
access, so one large circuit is hard to train. An ensemble of small circuits keeps each circuit
shallow and narrow, and boosting supplies a principled way to combine them. Whether such an
ensemble is useful is an empirical question, which is why classical baselines are part of the
design (see [Limits](#limits)).

## Boosting with quantum weak learners

Starting from a constant prediction, each stage `m` does four things:

1. Compute pseudo-residuals, the negative gradient of the loss at the current prediction.
2. Fit a weak learner to the pseudo-residuals by least squares, on a row and feature subsample.
3. Find the step size that minimises the loss along the learner's output (the line search).
4. Add the scaled learner to the model: `F_m(x) = F_{m-1}(x) + learning_rate * step * h_m(x)`.

Fitting to the *gradient* of a loss, rather than reweighting examples as AdaBoost does, lets
the same machinery handle squared, absolute, Huber, quantile, Poisson, logistic and multinomial
losses and losses you define yourself.

Two details make circuits workable as weak learners:

- **Bounded outputs.** A circuit's expectation value lies in [-1, 1], while residuals can be
  any size. Each learner standardises its target and fits a closed-form affine readout, and the
  per-stage line search then rescales the stage.
- **Random feature subspaces.** A learner with `q` qubits sees a random subset of at most `q`
  features each stage, so a problem with many features does not need that many qubits. The
  subsets also give a coarse `feature_importances_`.

An optional corrective step re-optimises all stage weights jointly. Because every learner's
outputs on the training rows are cached, it runs on a classical computer and costs no further
circuit executions.

## The QCNN

The default learner encodes the features as rotation angles, then applies layers of
convolution and pooling. A convolution layer applies the same small two-qubit block to
neighbouring qubits; a pooling layer entangles pairs and discards one qubit of each, halving
the active qubits until one remains. The model output is the expectation value of `Z` on that
qubit. The blocks use only CX and single-qubit rotations, so the parameter-shift rule gives
exact gradients on hardware, and any qubit count of at least two works. Alternatives (a
hardware-efficient ansatz, ZZ and IQP feature maps, data re-uploading, circuits of your own)
are covered in the [custom circuits tutorial](tutorials/custom-circuits.md).

## Engines and resource counting

Two execution engines sit behind one interface. The built-in engine is a NumPy statevector
simulator that is exact and noiseless and computes gradients with the adjoint method, which
makes development fast. The primitives engine wraps any Qiskit `BaseEstimatorV2` (the reference
primitive, Aer, fake-backend noise models, IBM Runtime) and computes gradients with the
parameter-shift rule.

Both report cost in the same unit, the *hardware-equivalent circuit execution*: one per
expectation value, plus two per shifted gate occurrence per sample for a gradient. Because the
definition does not depend on the engine, the count from a fast simulation predicts what a
hardware run will need, and `max_circuit_executions` turns it into a hard budget. The count is
not shots and not seconds; shots follow from the `precision` you request, and wall-clock time
depends on the device queue.

## Limits

- **Few qubits.** The default learner has four qubits, and learners are small by design.
  Qascade does not aim at problems that need many qubits in one circuit.
- **Simulation cost.** Simulating `n` qubits costs memory and time that grow as `2^n`, and
  primitives with parameter-shift gradients are far slower than the built-in engine. The
  circuit-execution count is the number to plan with, not the simulator's run time.
- **Noise.** On hardware, results depend on device noise and shot noise, and a resumed or
  repeated run is reproducible only up to that noise.
- **No claim of quantum advantage.** Qascade is a training method for ensembles of small
  circuits. It does not claim that these models beat classical ones, and on small tabular data
  the classical baselines are usually as accurate and much cheaper. Any result should be
  reported next to a classical baseline under the same interface, with the cost, over several
  seeds; the [baselines tutorial](tutorials/classical-baselines.md) shows how, and any
  scikit-learn regressor can be used as the weak learner for a like-for-like control.

## Where to go next

- [A first model](tutorials/first-model.md) for a worked example.
- The [FAQ](faq.md) for common questions.
- The [benchmarks](benchmarks.md) page for the performance yardstick.
