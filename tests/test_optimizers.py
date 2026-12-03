"""Tests for qascade.optimizers."""

from __future__ import annotations

import doctest
import pickle
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
from sklearn.base import clone

from qascade import optimizers
from qascade.execution._analysis import analyze_circuit
from qascade.learners import QNNRegressor, _weight_frequency, _WeightedMSE
from qascade.optimizers import (
    SPSA,
    Adam,
    BaseOptimizer,
    OptimizerResult,
    ScipyOptimizer,
    SequentialMinimizer,
    get_optimizer,
)

TARGET = np.array([1.0, -2.0, 0.5])
X0_ROSEN = np.array([-1.2, 1.0])


def quad(x: np.ndarray) -> float:
    return float(np.sum((x - TARGET) ** 2))


def quad_vg(x: np.ndarray) -> tuple[float, np.ndarray]:
    return quad(x), 2.0 * (x - TARGET)


def rosen(x: np.ndarray) -> float:
    return float(100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2)


def rosen_vg(x: np.ndarray) -> tuple[float, np.ndarray]:
    grad = np.array(
        [-400.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0]), 200.0 * (x[1] - x[0] ** 2)]
    )
    return rosen(x), grad


class Counter:
    """Independent call counter around an objective."""

    def __init__(self) -> None:
        self.fun_calls = 0
        self.vg_calls = 0

    def fun(self, f: Any) -> Any:
        def wrapped(x: np.ndarray) -> float:
            self.fun_calls += 1
            return f(x)

        return wrapped

    def vg(self, f: Any) -> Any:
        def wrapped(x: np.ndarray) -> tuple[float, np.ndarray]:
            self.vg_calls += 1
            return f(x)

        return wrapped


def _all_optimizers() -> list[BaseOptimizer]:
    return [
        Adam(),
        SPSA(),
        ScipyOptimizer("COBYLA"),
        ScipyOptimizer("L-BFGS-B"),
    ]


# ------------------------------------------------------------------------------------------
# convergence
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("optimizer", "atol"),
    [
        (Adam(learning_rate=0.1, max_iter=300, n_iter_no_change=None), 1e-2),
        (SPSA(max_iter=300), 5e-2),
        (ScipyOptimizer("COBYLA", max_iter=500), 1e-3),
        (ScipyOptimizer("L-BFGS-B"), 1e-6),
    ],
)
def test_convex_quadratic(optimizer: BaseOptimizer, atol: float) -> None:
    res = optimizer.minimize(quad, np.zeros(3), value_and_gradient=quad_vg, rng=0)
    assert isinstance(res, OptimizerResult)
    np.testing.assert_allclose(res.x, TARGET, atol=atol)
    assert np.isclose(res.fun, quad(res.x), atol=1e-12)
    assert res.n_iter == len(res.history)


@pytest.mark.parametrize(
    "method", ["COBYLA", "cobyqa", "Nelder-Mead", "powell", "BFGS", "CG", "slsqp", "l-bfgs-b"]
)
def test_scipy_methods_on_quadratic(method: str) -> None:
    res = ScipyOptimizer(method, max_iter=2000).minimize(
        quad, np.zeros(3), value_and_gradient=quad_vg
    )
    np.testing.assert_allclose(res.x, TARGET, atol=1e-3)
    assert res.converged


def test_rosenbrock_adam() -> None:
    res = Adam(learning_rate=0.05, max_iter=3000, n_iter_no_change=None).minimize(
        rosen, X0_ROSEN, value_and_gradient=rosen_vg
    )
    np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-2)


def test_rosenbrock_scipy() -> None:
    res = get_optimizer("lbfgs", max_iter=500).minimize(
        rosen, X0_ROSEN, value_and_gradient=rosen_vg
    )
    np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-4)
    res = get_optimizer("cobyla", max_iter=2000).minimize(rosen, X0_ROSEN)
    assert res.fun < 0.05


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rosenbrock_spsa_loose(seed: int) -> None:
    """SPSA on Rosenbrock with a hand-set gain: a loose check (f falls from 24.2 below 0.5).

    The calibrated default gain targets O(1) curvature (circuit angles) and is too large for
    Rosenbrock's valley (curvature ~200), so a fixed small gain is used here.
    """
    res = SPSA(
        max_iter=5000, learning_rate=0.02, perturbation=0.01, stability_constant=100
    ).minimize(rosen, X0_ROSEN, rng=seed)
    assert res.fun < 0.5
    assert res.x[0] > 0.2


def test_noisy_objective_spsa() -> None:
    noise = np.random.default_rng(123)

    def noisy(x: np.ndarray) -> float:
        return quad(x) + float(noise.normal(scale=0.05))

    res = SPSA(max_iter=400).minimize(noisy, np.zeros(3), rng=1)
    assert np.linalg.norm(res.x - TARGET) < 0.25


def test_noisy_objective_adam() -> None:
    noise = np.random.default_rng(321)

    def noisy_vg(x: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad = quad_vg(x)
        return value + float(noise.normal(scale=0.05)), grad + noise.normal(scale=0.3, size=3)

    res = Adam(learning_rate=0.05, max_iter=400, n_iter_no_change=None).minimize(
        quad, np.zeros(3), value_and_gradient=noisy_vg
    )
    assert np.linalg.norm(res.x - TARGET) < 0.25


# ------------------------------------------------------------------------------------------
# determinism and randomness
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("optimizer", _all_optimizers())
def test_deterministic_given_seed(optimizer: BaseOptimizer) -> None:
    a = optimizer.minimize(quad, np.zeros(3), value_and_gradient=quad_vg, rng=5)
    b = optimizer.minimize(
        quad, np.zeros(3), value_and_gradient=quad_vg, rng=np.random.default_rng(5)
    )
    np.testing.assert_array_equal(a.x, b.x)
    assert a.history == b.history
    assert a.n_function_evaluations == b.n_function_evaluations


def test_spsa_seed_matters_and_global_state_untouched() -> None:
    # inspecting the legacy global state is the point of this test
    state = np.random.get_state()  # noqa: NPY002
    a = SPSA(max_iter=20).minimize(quad, np.zeros(3), rng=1)
    b = SPSA(max_iter=20).minimize(quad, np.zeros(3), rng=2)
    c = SPSA(max_iter=20).minimize(quad, np.zeros(3), rng=None)
    assert not np.array_equal(a.x, b.x)
    assert c.n_iter == 20
    after = np.random.get_state()  # noqa: NPY002
    assert state[0] == after[0]
    np.testing.assert_array_equal(state[1], after[1])
    assert state[2:] == after[2:]


@pytest.mark.parametrize("rng", ["0", 1.5, True, np.random.RandomState(0)])
def test_bad_rng(rng: Any) -> None:
    with pytest.raises(TypeError, match="rng must be"):
        SPSA().minimize(quad, np.zeros(3), rng=rng)


# ------------------------------------------------------------------------------------------
# evaluation counts
# ------------------------------------------------------------------------------------------


def test_adam_counts_max_iter() -> None:
    counter = Counter()
    res = Adam(max_iter=7, n_iter_no_change=None).minimize(
        counter.fun(quad), np.zeros(3), value_and_gradient=counter.vg(quad_vg)
    )
    assert res.n_iter == 7
    assert res.n_gradient_evaluations == counter.vg_calls == 7
    # one final evaluation of the last (not yet evaluated) iterate
    assert res.n_function_evaluations == counter.fun_calls == 1
    assert not res.converged
    assert "Maximum" in res.message


def test_adam_early_stopping_counts() -> None:
    counter = Counter()
    res = Adam(learning_rate=0.1, max_iter=500, n_iter_no_change=3, tol=1e-3).minimize(
        counter.fun(quad), np.zeros(3), value_and_gradient=counter.vg(quad_vg)
    )
    assert res.converged
    assert res.n_iter < 500
    assert res.n_gradient_evaluations == counter.vg_calls == res.n_iter
    assert res.n_function_evaluations == counter.fun_calls == 0
    assert "did not improve" in res.message
    assert res.fun == min(res.history)


def test_adam_returns_best_iterate() -> None:
    # very large step: iterates overshoot, the best recorded one is x0
    x0 = np.array([0.9, -1.9, 0.4])
    res = Adam(learning_rate=10.0, max_iter=5, n_iter_no_change=None).minimize(
        quad, x0, value_and_gradient=quad_vg
    )
    np.testing.assert_array_equal(res.x, x0)
    assert res.fun == pytest.approx(quad(x0))
    assert res.history[0] == res.fun


def test_adam_final_evaluation_can_win() -> None:
    res = Adam(learning_rate=0.1, max_iter=1).minimize(
        quad, np.zeros(3), value_and_gradient=quad_vg
    )
    # the single step improves on x0, so the final iterate is returned
    assert res.fun < quad(np.zeros(3))
    assert res.n_function_evaluations == 1


def _reference_adam_history(
    vg: Any, x0: np.ndarray, lr: float, max_iter: int, beta1: float, beta2: float, eps: float
) -> list[float]:
    """Today's Adam update rule, written out, without schedules or clipping."""
    x = x0.copy()
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    history = []
    for k in range(max_iter):
        value, gradient = vg(x)
        history.append(value)
        m = beta1 * m + (1.0 - beta1) * gradient
        v = beta2 * v + (1.0 - beta2) * gradient * gradient
        m_hat = m / (1.0 - beta1 ** (k + 1))
        v_hat = v / (1.0 - beta2 ** (k + 1))
        x = x - lr * m_hat / (np.sqrt(v_hat) + eps)
    return history


def test_adam_defaults_are_bit_identical() -> None:
    x0 = np.array([-0.7, 1.3, 0.2])
    expected = _reference_adam_history(quad_vg, x0, 0.1, 25, 0.9, 0.999, 1e-8)
    res = Adam(learning_rate=0.1, max_iter=25, n_iter_no_change=None).minimize(
        quad, x0, value_and_gradient=quad_vg
    )
    assert res.history == expected  # exact float equality, not approx
    explicit = Adam(
        learning_rate=0.1, max_iter=25, n_iter_no_change=None, schedule=None, clip_norm=None
    ).minimize(quad, x0, value_and_gradient=quad_vg)
    np.testing.assert_array_equal(explicit.x, res.x)
    assert explicit.history == res.history


def _linear_run(schedule: Any, n: int, lr: float = 0.5, **kwargs: Any) -> Any:
    """Adam on f(x) = x with beta1 = beta2 = 0: each step is lr * g / (|g| + eps), g = 1."""

    def f(x: np.ndarray) -> float:
        return float(x[0])

    def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float(x[0]), np.array([1.0])

    return Adam(
        learning_rate=lr,
        max_iter=n,
        beta1=0.0,
        beta2=0.0,
        epsilon=1e-12,
        n_iter_no_change=None,
        schedule=schedule,
        **kwargs,
    ).minimize(f, np.zeros(1), value_and_gradient=vg)


@pytest.mark.parametrize(
    ("schedule", "kwargs", "multiplier"),
    [
        (None, {}, lambda t, n: 1.0),
        ("cosine", {}, lambda t, n: 0.5 * (1.0 + np.cos(np.pi * t / n))),
        ("exponential", {"decay": 0.8}, lambda t, n: 0.8**t),
        ("exponential", {"decay": 1.0}, lambda t, n: 1.0),
    ],
)
def test_schedule_multipliers(schedule: Any, kwargs: dict[str, Any], multiplier: Any) -> None:
    n, lr = 8, 0.5
    res = _linear_run(schedule, n, lr, **kwargs)
    # history[t] = x_t, so the step taken at iteration t is history[t] - history[t + 1]
    steps = -np.diff(res.history)
    np.testing.assert_allclose(steps, [lr * multiplier(t, n) for t in range(n - 1)], rtol=1e-9)


def test_callable_schedule_gets_t_and_max_iter() -> None:
    calls: list[tuple[int, int]] = []
    multipliers = [1.0, 0.0, 2.0, 0.5]

    def schedule(t: int, max_iter: int) -> float:
        calls.append((t, max_iter))
        return multipliers[t]

    res = _linear_run(schedule, 4, 0.5)
    assert calls == [(0, 4), (1, 4), (2, 4), (3, 4)]
    # a zero multiplier leaves the iterate where it is; a multiplier above one is allowed
    np.testing.assert_allclose(-np.diff(res.history), [0.5, 0.0, 1.0], rtol=1e-9)


@pytest.mark.parametrize("bad", [-0.5, float("nan"), float("inf"), "fast", None])
def test_callable_schedule_invalid_output(bad: Any) -> None:
    def schedule(t: int, max_iter: int) -> Any:
        return 1.0 if t < 2 else bad

    with pytest.raises(ValueError, match="iteration 2"):
        _linear_run(schedule, 5)


@pytest.mark.parametrize(
    ("gradient", "expected_gradient"),
    [((30.0, 40.0), (3.0, 4.0)), ((0.3, 0.4), (0.3, 0.4))],
)
def test_clip_norm_rescales_only_large_gradients(
    gradient: tuple[float, float], expected_gradient: tuple[float, float]
) -> None:
    # epsilon = 1 makes the first step gradient / (|gradient| + 1), linear in the gradient
    g = np.array(gradient)
    seen: list[np.ndarray] = []

    def callback(iteration: int, x: np.ndarray, value: float) -> None:
        seen.append(x)

    def vg(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float(g @ x), g

    res = Adam(
        learning_rate=1.0,
        max_iter=2,
        beta1=0.0,
        beta2=0.0,
        epsilon=1.0,
        n_iter_no_change=None,
        clip_norm=5.0,
    ).minimize(lambda x: float(g @ x), np.zeros(2), value_and_gradient=vg, callback=callback)
    # the callback at iteration 2 sees the iterate after one step
    c = np.array(expected_gradient)
    np.testing.assert_allclose(seen[1], -c / (np.abs(c) + 1.0), rtol=1e-12)
    assert res.n_iter == 2


def test_spsa_counts_with_calibration() -> None:
    counter = Counter()
    res = SPSA(max_iter=10, calibration_steps=4).minimize(counter.fun(quad), np.zeros(3), rng=0)
    final = res.n_function_evaluations - 2 * 4 - 2 * 10
    assert final in (1, 2)
    assert res.n_function_evaluations == counter.fun_calls
    assert res.n_gradient_evaluations == 0
    assert not res.converged


def test_spsa_counts_without_calibration_and_ignores_gradient() -> None:
    counter = Counter()
    res = SPSA(max_iter=10, learning_rate=0.1).minimize(
        counter.fun(quad), np.zeros(3), value_and_gradient=counter.vg(quad_vg), rng=0
    )
    assert counter.vg_calls == 0
    assert res.n_function_evaluations == counter.fun_calls
    assert res.n_function_evaluations - 20 in (1, 2)


def test_spsa_returns_best_when_diverging() -> None:
    x0 = np.array([0.9, -1.9, 0.4])
    counter = Counter()
    res = SPSA(max_iter=5, learning_rate=50.0, stability_constant=0.0).minimize(
        counter.fun(quad), x0, rng=0
    )
    np.testing.assert_array_equal(res.x, x0)
    assert res.fun == pytest.approx(quad(x0))
    assert res.n_function_evaluations == 2 * 5 + 2 == counter.fun_calls


def test_spsa_first_step_calibration() -> None:
    """In one dimension the central difference of a quadratic is exact: first step = first_step."""
    seen: list[np.ndarray] = []

    def cb(iteration: int, x: np.ndarray, value: float) -> None:
        seen.append(x)

    def f(x: np.ndarray) -> float:
        return float((x[0] - 3.0) ** 2)

    SPSA(max_iter=3, first_step=0.25).minimize(f, np.zeros(1), rng=0, callback=cb)
    assert abs(seen[1][0] - seen[0][0]) == pytest.approx(0.25)
    assert seen[1][0] > 0  # moved towards the minimum


def test_spsa_flat_objective_calibration() -> None:
    res = SPSA(max_iter=5).minimize(lambda x: 1.0, np.ones(2), rng=0)
    np.testing.assert_array_equal(res.x, np.ones(2))
    assert res.fun == 1.0
    assert res.n_function_evaluations == 2 * 5 + 2 * 5 + 1


@pytest.mark.parametrize(("method", "use_vg"), [("L-BFGS-B", True), ("L-BFGS-B", False),
                                                 ("COBYLA", True), ("SLSQP", True)])  # fmt: skip
def test_scipy_counts(method: str, use_vg: bool) -> None:
    counter = Counter()
    opt = ScipyOptimizer(method, max_iter=200)
    res = opt.minimize(
        counter.fun(quad),
        np.zeros(3),
        value_and_gradient=counter.vg(quad_vg) if use_vg else None,
    )
    assert res.n_function_evaluations == counter.fun_calls
    assert res.n_gradient_evaluations == counter.vg_calls
    if opt.accepts_gradient and use_vg:
        assert counter.fun_calls == 0
        assert counter.vg_calls > 0
    else:
        assert counter.vg_calls == 0
        assert counter.fun_calls > 0
    np.testing.assert_allclose(res.x, TARGET, atol=1e-3)


def test_scipy_not_converged_at_max_iter() -> None:
    res = ScipyOptimizer("COBYLA", max_iter=5).minimize(rosen, X0_ROSEN)
    assert not res.converged
    assert res.message


def test_scipy_options_and_tol() -> None:
    res = ScipyOptimizer("COBYLA", max_iter=500, tol=1e-8, options={"rhobeg": 0.5}).minimize(
        quad, np.zeros(3)
    )
    np.testing.assert_allclose(res.x, TARGET, atol=1e-5)


# ------------------------------------------------------------------------------------------
# callbacks
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("optimizer", _all_optimizers())
def test_callback_every_iteration(optimizer: BaseOptimizer) -> None:
    calls: list[tuple[int, np.ndarray, float]] = []

    def cb(iteration: int, x: np.ndarray, value: float) -> None:
        calls.append((iteration, x.copy(), value))
        x[:] = 1e9  # must not affect the optimiser

    res = optimizer.minimize(quad, np.zeros(3), value_and_gradient=quad_vg, rng=0, callback=cb)
    assert [c[0] for c in calls] == list(range(1, res.n_iter + 1))
    assert [c[2] for c in calls] == res.history
    assert res.n_iter > 0
    for _, x, _ in calls:
        assert x.shape == (3,)
    assert np.all(np.abs(res.x) < 1e3)


@pytest.mark.parametrize("optimizer", _all_optimizers())
def test_callback_stops_early(optimizer: BaseOptimizer) -> None:
    def cb(iteration: int, x: np.ndarray, value: float) -> bool:
        return iteration >= 3

    res = optimizer.minimize(rosen, X0_ROSEN, value_and_gradient=rosen_vg, rng=0, callback=cb)
    assert res.n_iter == 3
    assert len(res.history) == 3
    assert not res.converged
    assert "callback" in res.message


def test_adam_callback_value_matches_x() -> None:
    def cb(iteration: int, x: np.ndarray, value: float) -> None:
        assert value == pytest.approx(quad(x))

    Adam(max_iter=5).minimize(quad, np.zeros(3), value_and_gradient=quad_vg, callback=cb)


def test_spsa_stop_at_first_iteration_single_final_eval() -> None:
    counter = Counter()
    res = SPSA(max_iter=10, learning_rate=0.1).minimize(
        counter.fun(quad), np.zeros(3), rng=0, callback=lambda i, x, v: True
    )
    # best iterate == last iterate == x0, evaluated once more
    assert res.n_function_evaluations == 2 + 1 == counter.fun_calls
    np.testing.assert_array_equal(res.x, np.zeros(3))


# ------------------------------------------------------------------------------------------
# sklearn conventions
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("optimizer", _all_optimizers())
def test_clone_and_pickle(optimizer: BaseOptimizer) -> None:
    optimizer.set_params(max_iter=15)
    cloned = clone(optimizer)
    assert cloned is not optimizer
    assert cloned.get_params() == optimizer.get_params()
    restored = pickle.loads(pickle.dumps(optimizer))
    assert restored.get_params() == optimizer.get_params()
    a = optimizer.minimize(quad, np.zeros(3), value_and_gradient=quad_vg, rng=3)
    b = restored.minimize(quad, np.zeros(3), value_and_gradient=quad_vg, rng=3)
    np.testing.assert_array_equal(a.x, b.x)


def test_get_params_names() -> None:
    assert set(Adam().get_params()) == {
        "learning_rate", "max_iter", "beta1", "beta2", "epsilon", "tol", "n_iter_no_change",
        "schedule", "clip_norm", "decay",
    }  # fmt: skip
    assert set(ScipyOptimizer().get_params()) == {"method", "max_iter", "tol", "options"}
    assert "learning_rate" in SPSA().get_params()


def test_clone_keeps_schedule_and_clip_norm() -> None:
    def schedule(t: int, max_iter: int) -> float:
        return 1.0

    opt = Adam(schedule="exponential", clip_norm=1.0, decay=0.9)
    cloned = clone(opt)
    assert cloned.get_params() == opt.get_params()
    assert cloned.get_params()["schedule"] == "exponential"
    assert cloned.get_params()["clip_norm"] == 1.0
    assert pickle.loads(pickle.dumps(opt)).get_params() == opt.get_params()
    # a callable schedule is kept as it is by clone
    assert clone(Adam(schedule=schedule)).get_params()["schedule"] is schedule


def test_init_does_not_validate() -> None:
    opt = Adam(learning_rate=-1.0)  # no error until minimize
    with pytest.raises(ValueError, match="learning_rate must be positive"):
        opt.minimize(quad, np.zeros(3), value_and_gradient=quad_vg)


def test_requires_and_accepts_gradient() -> None:
    assert Adam.requires_gradient
    assert not SPSA.requires_gradient
    assert not ScipyOptimizer.requires_gradient
    assert Adam().accepts_gradient
    assert not SPSA().accepts_gradient
    assert ScipyOptimizer("l-bfgs-b").accepts_gradient
    assert not ScipyOptimizer("COBYLA").accepts_gradient


# ------------------------------------------------------------------------------------------
# validation
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("optimizer", "error", "match"),
    [
        (Adam(learning_rate=-0.1), ValueError, "learning_rate must be positive"),
        (Adam(learning_rate=0.0), ValueError, "learning_rate must be positive"),
        (Adam(learning_rate=float("nan")), ValueError, "finite"),
        (Adam(learning_rate="0.1"), TypeError, "real number"),
        (Adam(max_iter=0), ValueError, "max_iter must be at least 1"),
        (Adam(max_iter=2.5), TypeError, "max_iter must be an integer"),
        (Adam(beta1=1.0), ValueError, r"beta1 must be in \[0, 1\)"),
        (Adam(beta2=-0.1), ValueError, "beta2"),
        (Adam(epsilon=0.0), ValueError, "epsilon"),
        (Adam(tol=-1.0), ValueError, "tol must be non-negative"),
        (Adam(n_iter_no_change=0), ValueError, "n_iter_no_change"),
        (Adam(schedule="linear"), ValueError, "schedule must be None"),
        (Adam(schedule=3), TypeError, "schedule must be None"),
        (Adam(clip_norm=0.0), ValueError, "clip_norm must be positive"),
        (Adam(clip_norm=-1.0), ValueError, "clip_norm must be positive"),
        (Adam(clip_norm="1"), TypeError, "real number"),
        (Adam(decay=0.0), ValueError, r"decay must be in \(0, 1\]"),
        (Adam(decay=1.5), ValueError, r"decay must be in \(0, 1\]"),
        (Adam(decay=float("nan")), ValueError, "finite"),
        (Adam(decay=True), TypeError, "real number"),
        (SPSA(max_iter=0), ValueError, "max_iter must be at least 1"),
        (SPSA(learning_rate=-1.0), ValueError, "learning_rate must be positive"),
        (SPSA(perturbation=0.0), ValueError, "perturbation must be positive"),
        (SPSA(alpha=0.0), ValueError, "alpha"),
        (SPSA(gamma=-1.0), ValueError, "gamma"),
        (SPSA(stability_constant=-1.0), ValueError, "stability_constant"),
        (SPSA(first_step=0.0), ValueError, "first_step"),
        (SPSA(calibration_steps=0), ValueError, "calibration_steps"),
        (SPSA(max_iter=True), TypeError, "max_iter must be an integer"),
        (ScipyOptimizer("bogus"), ValueError, "Unsupported method 'bogus'.*COBYLA"),
        (ScipyOptimizer("TNC"), ValueError, "Unsupported method"),
        (ScipyOptimizer(3), TypeError, "method must be a string"),
        (ScipyOptimizer(max_iter=0), ValueError, "max_iter must be at least 1"),
        (ScipyOptimizer(tol=0.0), ValueError, "tol must be positive"),
        (ScipyOptimizer(options=[1]), TypeError, "options must be a dict"),
        (ScipyOptimizer(options={"maxiter": 3}), ValueError, "set max_iter instead"),
    ],
)
def test_invalid_parameters(optimizer: BaseOptimizer, error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        optimizer.minimize(quad, np.zeros(3), value_and_gradient=quad_vg)


def test_adam_requires_gradient_message() -> None:
    with pytest.raises(ValueError, match=r"optimizer='spsa'.*optimizer='cobyla'"):
        Adam().minimize(quad, np.zeros(3))


def test_counted_objective_without_gradient() -> None:
    obj = optimizers._CountedObjective(quad, None, 3)
    assert not obj.has_gradient
    with pytest.raises(ValueError, match="value_and_gradient was not given"):
        obj.value_and_gradient(np.zeros(3))


@pytest.mark.parametrize("optimizer", _all_optimizers())
def test_empty_x0(optimizer: BaseOptimizer) -> None:
    counter = Counter()
    res = optimizer.minimize(
        counter.fun(lambda x: 4.0), [], value_and_gradient=counter.vg(lambda x: (4.0, x))
    )
    assert res.x.shape == (0,)
    assert res.fun == 4.0
    assert res.n_iter == 0
    assert res.n_function_evaluations == counter.fun_calls == 1
    assert res.n_gradient_evaluations == counter.vg_calls == 0
    assert res.converged
    assert res.history == []


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"x0": np.zeros((2, 2))}, ValueError, "one-dimensional"),
        ({"x0": [np.nan, 0.0, 0.0]}, ValueError, "non-finite"),
        ({"fun": 3}, TypeError, "fun must be callable"),
        ({"value_and_gradient": 3}, TypeError, "value_and_gradient must be callable"),
        ({"callback": 3}, TypeError, "callback must be callable"),
    ],
)
def test_bad_minimize_arguments(kwargs: dict[str, Any], error: type, match: str) -> None:
    args: dict[str, Any] = {"fun": quad, "x0": np.zeros(3), "value_and_gradient": quad_vg}
    args.update(kwargs)
    fun, x0 = args.pop("fun"), args.pop("x0")
    with pytest.raises(error, match=match):
        Adam().minimize(fun, x0, **args)


@pytest.mark.parametrize(
    ("vg", "error", "match"),
    [
        (lambda x: (np.inf, x), ValueError, "non-finite value"),
        (lambda x: (1.0, np.zeros(2)), ValueError, r"gradient of shape \(2,\)"),
        (lambda x: (1.0, np.full(3, np.nan)), ValueError, "non-finite gradient"),
        (lambda x: 1.0, TypeError, r"tuple \(value, gradient\)"),
        (lambda x: (1.0, x, x), TypeError, r"tuple \(value, gradient\)"),
        (lambda x: (np.ones(2), x), ValueError, "must return a scalar"),
    ],
)
def test_bad_gradient_outputs(vg: Any, error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        Adam().minimize(quad, np.zeros(3), value_and_gradient=vg)


def test_non_finite_function_value() -> None:
    with pytest.raises(ValueError, match="non-finite value"):
        SPSA(max_iter=3).minimize(lambda x: float("nan"), np.zeros(2), rng=0)


def test_scalar_array_value_accepted() -> None:
    res = SPSA(max_iter=3).minimize(lambda x: np.array([quad(x)]), np.zeros(3), rng=0)
    assert isinstance(res.fun, float)


# ------------------------------------------------------------------------------------------
# get_optimizer
# ------------------------------------------------------------------------------------------


def test_get_optimizer_names() -> None:
    assert isinstance(get_optimizer("adam"), Adam)
    assert isinstance(get_optimizer(" SPSA "), SPSA)
    cobyla = get_optimizer("COBYLA")
    assert isinstance(cobyla, ScipyOptimizer)
    assert cobyla.method == "COBYLA"
    assert get_optimizer("LBFGS").method == "L-BFGS-B"


def test_get_optimizer_instance_is_cloned() -> None:
    original = SPSA(max_iter=5)
    built = get_optimizer(original, max_iter=9, learning_rate=0.2)
    assert built is not original
    assert original.max_iter == 5
    assert original.learning_rate is None
    assert built.max_iter == 9
    assert built.learning_rate == 0.2


def test_get_optimizer_none_overrides_ignored() -> None:
    built = get_optimizer(SPSA(learning_rate=0.4), learning_rate=None, beta1=None)
    assert built.learning_rate == 0.4
    cobyla = get_optimizer("cobyla", max_iter=30, learning_rate=None)
    assert cobyla.max_iter == 30


def test_get_optimizer_errors() -> None:
    with pytest.raises(TypeError, match=r"ScipyOptimizer has no parameter 'learning_rate'.*"
                                        r"\['max_iter', 'method', 'options', 'tol'\]"):  # fmt: skip
        get_optimizer("cobyla", learning_rate=0.1)
    with pytest.raises(ValueError, match=r"Unknown optimizer 'sgd'.*'adam'"):
        get_optimizer("sgd")
    with pytest.raises(TypeError, match="name or a BaseOptimizer"):
        get_optimizer(3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="learning_rate must be positive"):
        get_optimizer("adam", learning_rate=-1)


def test_qnn_regressor_fits_with_schedule_and_clipping() -> None:
    X = np.linspace(-1.0, 1.0, 12).reshape(-1, 1)
    y = np.cos(np.pi * X[:, 0])
    # with an optimiser instance, QNNRegressor uses the instance's max_iter
    adam = Adam(schedule="cosine", clip_norm=1.0, max_iter=5)
    model = QNNRegressor(n_qubits=2, optimizer=adam, random_state=0).fit(X, y)
    assert 1 <= model.n_iter_ <= 5
    assert np.all(np.isfinite(model.loss_curve_))
    assert np.all(np.isfinite(model.predict(X)))
    assert clone(model).optimizer.get_params() == adam.get_params()


def test_docstring_examples() -> None:
    result = doctest.testmod(optimizers, raise_on_error=False)
    assert result.attempted > 0
    assert result.failed == 0


def test_adam_pickled_without_schedule_parameters_loads_with_defaults():
    old = Adam(learning_rate=0.05, max_iter=7)
    for name in ("schedule", "clip_norm", "decay"):
        delattr(old, name)  # as pickled before these parameters existed
    loaded = pickle.loads(pickle.dumps(old))
    params = clone(loaded).get_params()
    assert params["schedule"] is None
    assert params["clip_norm"] is None
    assert params["decay"] == 0.95
    assert params["learning_rate"] == 0.05
    vg = lambda x: (float(np.sum((x - 1) ** 2)), 2 * (x - 1))  # noqa: E731
    res = loaded.minimize(lambda x: vg(x)[0], np.zeros(2), value_and_gradient=vg)
    expected = Adam(learning_rate=0.05, max_iter=7).minimize(
        lambda x: vg(x)[0], np.zeros(2), value_and_gradient=vg
    )
    np.testing.assert_array_equal(res.x, expected.x)


# ------------------------------------------------------------------------------------------
# sequential minimisation (Rotosolve)
# ------------------------------------------------------------------------------------------


def _wrap(angle: Any) -> Any:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def test_sequential_one_step_exact_single_frequency() -> None:
    counter = Counter()
    fun = counter.fun(lambda x: float(0.7 + 1.3 * np.cos(x[0] + 0.4)))
    res = SequentialMinimizer(max_iter=1, frequency=1).minimize(fun, [2.0])
    assert _wrap(res.x[0] - (np.pi - 0.4)) == pytest.approx(0.0, abs=1e-8)
    assert res.fun == pytest.approx(0.7 - 1.3, abs=1e-10)
    assert res.n_function_evaluations == counter.fun_calls == 3 + 1


def test_sequential_one_step_exact_two_frequencies() -> None:
    def f(x: np.ndarray) -> float:
        return float(0.3 + np.cos(x[0] - 0.5) + 0.8 * np.sin(2 * x[0] + 1.0))

    grid = np.linspace(-np.pi, np.pi, 200001)
    values = 0.3 + np.cos(grid - 0.5) + 0.8 * np.sin(2 * grid + 1.0)
    res = SequentialMinimizer(max_iter=1, frequency=2).minimize(f, [0.1])
    assert res.fun == pytest.approx(values.min(), abs=1e-8)
    assert res.fun == pytest.approx(f(res.x))
    # frequency 1 cannot represent the second harmonic: strictly worse here
    worse = SequentialMinimizer(max_iter=1, frequency=1).minimize(f, [0.1])
    assert worse.fun > res.fun + 1e-3


def test_sequential_finds_global_minimum_among_several() -> None:
    def f(x: np.ndarray) -> float:
        return float(np.cos(2 * x[0]) + 0.3 * np.cos(x[0]))

    best = min(f(np.array([t])) for t in np.linspace(-np.pi, np.pi, 100001))
    for start in (0.0, 1.0, 2.5):
        res = SequentialMinimizer(max_iter=1, frequency=2).minimize(f, [start])
        assert res.fun == pytest.approx(best, abs=1e-8)


def test_sequential_separable_sum_converges_in_one_sweep() -> None:
    shifts = np.array([0.3, -1.1, 2.0, 0.9])

    def f(x: np.ndarray) -> float:
        return float(np.sum(1.0 - np.cos(x - shifts)))

    res = SequentialMinimizer(max_iter=1, frequency=1).minimize(f, np.zeros(4))
    np.testing.assert_allclose(_wrap(res.x - shifts), 0.0, atol=1e-7)
    assert res.fun == pytest.approx(0.0, abs=1e-10)


def test_sequential_squared_error_of_shared_rotations_needs_frequency_2r() -> None:
    # an output with R = 2 occurrences of the angle has degree 2, its squared error degree 4
    def out(t: Any) -> Any:
        return 0.6 * np.cos(t + 0.2) + 0.4 * np.cos(2 * t - 0.7)

    def f(x: np.ndarray) -> float:
        return float((out(x[0]) - 0.25) ** 2)

    grid = np.linspace(-np.pi, np.pi, 400001)
    exact = SequentialMinimizer(max_iter=1, frequency=4).minimize(f, [0.3])
    assert exact.fun == pytest.approx(((out(grid) - 0.25) ** 2).min(), abs=1e-9)


@pytest.mark.parametrize("frequency", [1, 2, 3])
@pytest.mark.parametrize("n", [1, 3])
def test_sequential_evaluation_counts(frequency: int, n: int) -> None:
    counter = Counter()
    res = SequentialMinimizer(max_iter=4, frequency=frequency, n_iter_no_change=None).minimize(
        counter.fun(lambda x: float(np.sum(np.cos(x)))), np.ones(n)
    )
    assert res.n_iter == 4
    assert res.n_function_evaluations == counter.fun_calls == 4 * n * (2 * frequency + 1) + 1
    assert res.n_gradient_evaluations == 0


def test_sequential_history_best_iterate_and_final_evaluation() -> None:
    def f(x: np.ndarray) -> float:
        return float(np.sum(1.0 - np.cos(x - 0.5)) + 0.1 * np.cos(2 * x[0]))

    res = SequentialMinimizer(max_iter=6, frequency=2, n_iter_no_change=None).minimize(
        f, [2.0, -1.0]
    )
    assert len(res.history) == res.n_iter == 6
    assert res.history[0] == pytest.approx(f(np.array([2.0, -1.0])))
    assert res.fun == pytest.approx(f(res.x))
    assert res.fun <= min(res.history) + 1e-12
    assert res.history[-1] <= res.history[0]


def test_sequential_never_returns_worse_than_start() -> None:
    # wrong frequency on purpose: the reconstruction is only approximate
    def f(x: np.ndarray) -> float:
        return float(np.sum(np.cos(3 * x) + 0.5 * np.cos(x)))

    x0 = np.array([0.4, 1.7])
    res = SequentialMinimizer(max_iter=5, frequency=1, n_iter_no_change=None).minimize(f, x0)
    assert res.fun <= f(x0) + 1e-12


def test_sequential_early_stopping() -> None:
    counter = Counter()
    res = SequentialMinimizer(max_iter=50, frequency=1, n_iter_no_change=2).minimize(
        counter.fun(lambda x: float(np.sum(1.0 - np.cos(x - 1.0)))), np.zeros(2), rng=0
    )
    assert res.converged
    assert "sweeps" in res.message
    assert res.n_iter < 50
    assert res.n_function_evaluations == counter.fun_calls
    assert res.fun == pytest.approx(0.0, abs=1e-9)
    assert len(res.history) == res.n_iter


def test_sequential_tol_counts_small_gains_as_no_change() -> None:
    res = SequentialMinimizer(max_iter=50, frequency=1, tol=1e9, n_iter_no_change=2).minimize(
        lambda x: float(np.sum(1.0 - np.cos(x - 1.0))), np.zeros(2)
    )
    assert res.converged
    assert res.n_iter == 3


def test_sequential_callback_stops_and_counts() -> None:
    counter = Counter()
    seen: list[tuple[int, float]] = []

    def cb(iteration: int, x: np.ndarray, value: float) -> bool:
        seen.append((iteration, value))
        return iteration >= 2

    res = SequentialMinimizer(max_iter=10, frequency=1, n_iter_no_change=None).minimize(
        counter.fun(lambda x: float(np.sum(1.0 - np.cos(x - 1.0)))), np.zeros(3), callback=cb
    )
    assert res.n_iter == 2 == len(res.history)
    assert [s[0] for s in seen] == [1, 2]
    assert [s[1] for s in seen] == res.history
    assert not res.converged
    assert "callback" in res.message
    # one full sweep, then the first coordinate of the stopping sweep; no final evaluation
    assert res.n_function_evaluations == counter.fun_calls == 3 * 3 + 3


def test_sequential_random_order_is_seeded_and_covers_all_coordinates() -> None:
    shifts = np.array([0.3, -1.1, 2.0, 0.9])

    def f(x: np.ndarray) -> float:
        return float(np.sum(1.0 - np.cos(x - shifts)))

    opt = SequentialMinimizer(max_iter=1, frequency=1, order="random")
    a = opt.minimize(f, np.zeros(4), rng=7)
    b = opt.minimize(f, np.zeros(4), rng=7)
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_allclose(_wrap(a.x - shifts), 0.0, atol=1e-7)


def test_sequential_does_not_move_on_flat_objective() -> None:
    res = SequentialMinimizer(max_iter=2, frequency=2, n_iter_no_change=None).minimize(
        lambda x: 3.0, np.array([0.5, -0.2])
    )
    np.testing.assert_array_equal(res.x, [0.5, -0.2])
    assert res.fun == 3.0


def test_sequential_ignores_gradient_and_does_not_require_it() -> None:
    assert not SequentialMinimizer.requires_gradient
    assert not SequentialMinimizer().accepts_gradient
    res = SequentialMinimizer(max_iter=1, frequency=2).minimize(
        quad, np.zeros(3), value_and_gradient=quad_vg
    )
    assert res.n_gradient_evaluations == 0


def test_sequential_clone_pickle_and_params() -> None:
    opt = SequentialMinimizer(max_iter=3, frequency=4, order="random", tol=1e-3)
    assert sorted(opt.get_params()) == [
        "frequency",
        "max_iter",
        "n_iter_no_change",
        "order",
        "tol",
    ]
    assert clone(opt).get_params() == opt.get_params()
    assert pickle.loads(pickle.dumps(opt)).get_params() == opt.get_params()


@pytest.mark.parametrize(
    ("optimizer", "error", "match"),
    [
        (SequentialMinimizer(max_iter=0), ValueError, "max_iter must be at least 1"),
        (SequentialMinimizer(max_iter=1.5), TypeError, "max_iter must be an integer"),
        (SequentialMinimizer(frequency=0), ValueError, "frequency must be at least 1"),
        (SequentialMinimizer(frequency=True), TypeError, "frequency must be an integer"),
        (SequentialMinimizer(order="shuffled"), ValueError, "order must be"),
        (SequentialMinimizer(order=1), TypeError, "order must be"),
        (SequentialMinimizer(tol=-1.0), ValueError, "tol must be non-negative"),
        (SequentialMinimizer(n_iter_no_change=0), ValueError, "n_iter_no_change"),
    ],
)
def test_sequential_invalid_parameters(optimizer: BaseOptimizer, error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        optimizer.minimize(quad, np.zeros(3))


def test_sequential_empty_x0() -> None:
    res = SequentialMinimizer().minimize(lambda x: 2.5, [])
    assert res.fun == 2.5
    assert res.n_function_evaluations == 1


def test_get_optimizer_sequential_names() -> None:
    assert isinstance(get_optimizer("sequential"), SequentialMinimizer)
    assert isinstance(get_optimizer(" Rotosolve "), SequentialMinimizer)
    built = get_optimizer("sequential", max_iter=4, learning_rate=None)
    assert built.max_iter == 4
    with pytest.raises(TypeError, match="no parameter 'learning_rate'"):
        get_optimizer("sequential", learning_rate=0.1)


def _regression_problem() -> tuple[np.ndarray, np.ndarray]:
    X = np.linspace(-1.0, 1.0, 16).reshape(-1, 1)
    return X, np.cos(np.pi * X[:, 0])


def test_qnn_regressor_with_sequential_optimizer() -> None:
    X, y = _regression_problem()
    seq = QNNRegressor(n_qubits=2, optimizer="sequential", max_iter=4, random_state=0).fit(X, y)
    adam = QNNRegressor(n_qubits=2, optimizer="adam", max_iter=30, random_state=0).fit(X, y)
    assert 1 <= seq.n_iter_ <= 4
    assert np.all(np.isfinite(seq.loss_curve_))
    assert seq.loss_curve_[-1] <= seq.loss_curve_[0]
    # comparable to Adam on a tiny problem: loosely, within a generous factor
    assert seq.loss_curve_[-1] <= max(2.0 * min(adam.loss_curve_), 0.05)
    assert clone(seq).get_params()["optimizer"] == "sequential"


def test_qnn_regressor_sequential_warns_for_learning_rate_init() -> None:
    X, y = _regression_problem()
    model = QNNRegressor(
        n_qubits=2, optimizer="sequential", max_iter=1, learning_rate_init=0.1, random_state=0
    )
    with pytest.warns(UserWarning, match="learning_rate_init"):
        model.fit(X, y)


# ------------------------------------------------------------------------------------------
# frequency="auto" in the learners
# ------------------------------------------------------------------------------------------


class _RecordingSequential(SequentialMinimizer):
    """Records the frequency each run actually used."""

    seen: ClassVar[list[Any]] = []

    def _run(self, objective: Any, x: Any, rng: Any, callback: Any) -> Any:
        _RecordingSequential.seen.append(self.frequency)
        return super()._run(objective, x, rng, callback)


def _fit_problem(n_qubits: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.uniform(-1.0, 1.0, size=(20, n_qubits))
    return X, np.cos(np.pi * X[:, 0]) * X[:, 1]


def _occurrences(model: QNNRegressor) -> np.ndarray:
    counts = analyze_circuit(model._circuit, model._parameters).shift_counts[
        model._n_feature_parameters :
    ]
    return np.asarray(counts)


def test_sequential_standalone_auto_raises() -> None:
    assert SequentialMinimizer().frequency == "auto"
    with pytest.raises(ValueError, match=r"resolved by the Qascade learners.*integer frequency"):
        SequentialMinimizer().minimize(quad, np.zeros(3))
    with pytest.raises(TypeError, match="frequency must be an integer"):
        SequentialMinimizer(frequency="fast").minimize(quad, np.zeros(3))


def test_auto_frequency_is_twice_max_occurrences_for_default_qcnn() -> None:
    X, y = _fit_problem(4)
    _RecordingSequential.seen.clear()
    opt = _RecordingSequential(max_iter=1)
    model = QNNRegressor(n_qubits=4, optimizer=opt, random_state=0).fit(X, y)
    occurrences = _occurrences(model)
    assert occurrences.max() > 1  # the default QCNN shares weights
    assert _RecordingSequential.seen == [2 * int(occurrences.max())]
    assert opt.frequency == "auto"  # the user's object is not mutated
    assert model.optimizer.frequency == "auto"
    assert _weight_frequency(
        model._circuit, model._parameters, model._n_feature_parameters
    ) == 2 * int(occurrences.max())


def test_auto_frequency_for_hardware_efficient_is_two() -> None:
    X, y = _fit_problem(3)
    _RecordingSequential.seen.clear()
    model = QNNRegressor(
        n_qubits=3, ansatz="hardware_efficient", optimizer=_RecordingSequential(max_iter=1)
    ).fit(X, y)
    assert _occurrences(model).max() == 1
    assert _RecordingSequential.seen == [2]


def test_explicit_frequency_is_respected() -> None:
    X, y = _fit_problem(4)
    _RecordingSequential.seen.clear()
    QNNRegressor(
        n_qubits=4, optimizer=_RecordingSequential(max_iter=1, frequency=3), random_state=0
    ).fit(X, y)
    assert _RecordingSequential.seen == [3]


def test_auto_frequency_by_name_resolves_too() -> None:
    X, y = _fit_problem(4)
    model = QNNRegressor(n_qubits=4, optimizer="sequential", max_iter=1, random_state=0)
    model.fit(X, y)
    assert clone(model).get_params()["optimizer"] == "sequential"


def test_reconstruction_is_exact_for_the_learner_objective() -> None:
    X, y = _fit_problem(4)
    model = QNNRegressor(n_qubits=4, optimizer="sequential", max_iter=1, random_state=0)
    model.fit(X, y)
    compiled = model._get_compiled()
    angles = model._derive_parameters(model._scale_inputs(X))
    target = (y - y.mean()) / np.max(np.abs(y - y.mean()))
    objective = _WeightedMSE(
        compiled, angles, target, np.ones(len(y)), None, np.random.default_rng(0)
    )
    k = _weight_frequency(model._circuit, model._parameters, model._n_feature_parameters)
    rng = np.random.default_rng(1)
    base = rng.uniform(-np.pi, np.pi, size=len(model.weights_))
    shared = int(np.argmax(_occurrences(model)))
    for j in {shared, 0, len(base) - 1}:

        def along(t: Any, j: int = j) -> float:
            w = base.copy()
            w[j] = t
            return objective.value(w)

        points = 2.0 * np.pi * np.arange(2 * k + 1) / (2 * k + 1)
        a0, a, b = optimizers._fit_trigonometric(np.array([along(t) for t in points]))
        for t in rng.uniform(-np.pi, np.pi, size=5):
            harmonics = np.arange(1, k + 1)
            rebuilt = a0 + np.cos(harmonics * t) @ a + np.sin(harmonics * t) @ b
            assert rebuilt == pytest.approx(along(t), abs=1e-9)
        if j == shared:
            # one degree too low is visibly wrong for the most shared weight
            low = 2 * (k - 1) + 1
            pts = 2.0 * np.pi * np.arange(low) / low
            a0, a, b = optimizers._fit_trigonometric(np.array([along(t) for t in pts]))
            h = np.arange(1, a.size + 1)
            assert abs(a0 + np.cos(h * 0.77) @ a + np.sin(h * 0.77) @ b - along(0.77)) > 1e-6


def test_auto_frequency_rejects_non_rotation_and_non_integer_slopes() -> None:
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    x, w = Parameter("x"), Parameter("w")
    half = QuantumCircuit(1)
    half.rx(x, 0)
    half.ry(0.5 * w, 0)
    with pytest.raises(ValueError, match=r"non-integer slope.*explicit integer"):
        _weight_frequency(half, (x, w), 1)
    nonrot = QuantumCircuit(1)
    nonrot.rx(x, 0)
    nonrot.u(w, 0.1, 0.2, 0)
    with pytest.raises(ValueError, match=r"not a Pauli rotation.*explicit integer"):
        _weight_frequency(nonrot, (x, w), 1)
    twice = QuantumCircuit(1)
    twice.rx(x, 0)
    twice.ry(2 * w, 0)
    twice.rz(w, 0)
    assert _weight_frequency(twice, (x, w), 1) == 6


def test_sequential_vs_adam_on_four_qubit_qcnn() -> None:
    X, y = _fit_problem(4)
    seq = QNNRegressor(n_qubits=4, optimizer="sequential", max_iter=3, random_state=0).fit(X, y)
    adam = QNNRegressor(n_qubits=4, optimizer="adam", max_iter=30, random_state=0).fit(X, y)
    print(
        f"sequential: loss {seq.loss_curve_[-1]:.5f}, "
        f"executions {seq.usage_.circuit_executions}; "
        f"adam: loss {adam.loss_curve_[-1]:.5f}, executions {adam.usage_.circuit_executions}"
    )
    assert seq.loss_curve_[-1] <= seq.loss_curve_[0]
    assert seq.loss_curve_[-1] <= 1.5 * adam.loss_curve_[-1] + 0.05


# --------------------------------------------------------------------------------------------
# SciPy's legacy callback convention (before 1.17 for SLSQP, before 1.14 for COBYLA): the
# callback receives the current point as an ndarray, not an OptimizeResult.
# --------------------------------------------------------------------------------------------


def _sphere(x: np.ndarray) -> float:
    return float(np.sum((x - 1.0) ** 2))


def _sphere_vg(x: np.ndarray) -> tuple[float, np.ndarray]:
    return _sphere(x), 2.0 * (x - 1.0)


def _legacy_scipy(script: list[tuple[np.ndarray, bool]]) -> Any:
    """Fake ``scipy.optimize.minimize`` that calls the callback with ndarrays.

    Each ``(point, evaluate)`` entry evaluates the objective at ``point`` first when ``evaluate``
    is true, then calls the callback with the point.
    """

    def fake_minimize(fun, x0, *, jac=False, method, tol, options, callback):
        for point, evaluate in script:
            if evaluate:
                fun(np.copy(point))
            callback(np.copy(point))
        return SimpleNamespace(x=np.copy(script[-1][0]), fun=0.0, success=True, message="")

    return fake_minimize


_POINTS = [np.array([0.5, 0.0]), np.array([0.7, 0.2]), np.array([0.9, 0.4])]


@pytest.mark.parametrize("method", ["COBYLA", "SLSQP"])
def test_legacy_callback_uses_recorded_values(monkeypatch, method):
    """An ndarray callback gets its value from the evaluation at the same point (no extra call)."""
    script = [(point, True) for point in _POINTS]
    monkeypatch.setattr(optimizers, "_scipy_minimize", _legacy_scipy(script))
    value_and_gradient = _sphere_vg if method == "SLSQP" else None
    res = ScipyOptimizer(method=method).minimize(
        _sphere, np.zeros(2), value_and_gradient=value_and_gradient
    )
    assert res.history == [_sphere(point) for point in _POINTS]
    assert res.n_iter == len(_POINTS)
    if value_and_gradient is None:
        assert res.n_function_evaluations == len(_POINTS)
    else:
        assert res.n_gradient_evaluations == len(_POINTS)
        assert res.n_function_evaluations == 0


def test_legacy_callback_evaluates_unknown_point_once(monkeypatch):
    """A point that was never evaluated is evaluated once, and that evaluation is counted."""
    script = [(point, False) for point in _POINTS]
    monkeypatch.setattr(optimizers, "_scipy_minimize", _legacy_scipy(script))
    res = ScipyOptimizer(method="COBYLA").minimize(_sphere, np.zeros(2))
    assert res.history == [_sphere(point) for point in _POINTS]
    assert res.n_function_evaluations == len(_POINTS)


def test_legacy_callback_record_keeps_only_recent_points(monkeypatch):
    """The record holds the last 8 evaluations; an older point is evaluated again."""
    first = np.array([0.1, 0.1])
    rest = [np.array([0.2 + 0.01 * k, 0.3]) for k in range(8)]
    script = [(point, True) for point in [first, *rest]] + [(first, False)]
    monkeypatch.setattr(optimizers, "_scipy_minimize", _legacy_scipy(script))
    res = ScipyOptimizer(method="COBYLA").minimize(_sphere, np.zeros(2))
    assert res.history == [_sphere(point) for point, _ in script]
    assert res.n_function_evaluations == len(script)  # nine recorded, one re-evaluated
