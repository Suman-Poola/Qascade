# Examples gallery

The `examples/` directory of the repository holds small scripts you can run as they are. Run
them from the repository root with `python examples/<name>.py`. Each finishes in about a minute
or less on a laptop and uses the built-in simulator unless it says otherwise. The ones that
draw a figure need matplotlib and write the PNG next to the script.

## `demo.py`: two-moons against classical controls

Fits boosted 4-qubit QCNNs (plain and with the corrective step) on the two-moons data, next to
the same booster with decision stumps and scikit-learn's gradient boosting with stumps. It
prints train and test accuracy, circuit executions and fit time for each, shows test accuracy
stage by stage, round-trips a model through `save` and `load_model`, and draws the decision
boundaries.

![Decision boundaries of three models on two-moons](https://raw.githubusercontent.com/Suman-Poola/Qascade/main/examples/demo_decision_boundaries.png)

## `regression_early_stopping.py`: staged scores

Fits a boosted QCNN regressor to four features of the diabetes data with `n_iter_no_change`, so
boosting stops when the validation loss stops improving, then plots the training and test R^2
after every stage with `staged_predict`. It is the code behind the
[first tutorial](tutorials/first-model.md#early-stopping) as a script.

![Staged R^2 of a boosted QCNN regressor](https://raw.githubusercontent.com/Suman-Poola/Qascade/main/examples/regression_early_stopping.png)

## `classifier_vs_classical.py`: reporting a comparison

Compares a boosted QCNN classifier with the same booster using stumps, scikit-learn's gradient
boosting and a small MLP over three seeds, and prints mean and standard deviation of test
accuracy together with the circuit-execution cost. It makes no claim that the quantum model is
better; it shows the reporting pattern from the
[baselines tutorial](tutorials/classical-baselines.md).

![Test accuracy of four classifiers over three seeds](https://raw.githubusercontent.com/Suman-Poola/Qascade/main/examples/classifier_vs_classical.png)

## `fake_backend.py`: a noisy fake IBM device

Fits the same small boosted classifier on the built-in exact simulator and on Aer with the noise
model of the fake `FakeManilaV2` device (a transpiling pass manager and `precision=0.05`), then
prints the circuit-execution count for each, which is identical, and how far noise moves the
decision function. It needs the `aer` and `ibm` extras and no account. See the
[hardware tutorial](tutorials/ibm-hardware.md).
