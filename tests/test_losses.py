"""Tests for qascade.losses."""

from __future__ import annotations

import copy
import doctest

import numpy as np
import pytest
from packaging.version import Version
from scipy.optimize import minimize_scalar

import qascade.losses as losses_mod
from qascade.losses import (
    AbsoluteError,
    BaseLoss,
    CustomLoss,
    HuberLoss,
    LogLoss,
    MultinomialLoss,
    PoissonLoss,
    QuantileLoss,
    SquaredError,
    _minimize_1d,
    _weighted_quantile,
    get_loss,
)

N = 40


def _quartic_loss(y, f):
    return (y - f) ** 4 + 0.5 * (y - f) ** 2


def _quartic_grad(y, f):
    return -4 * (y - f) ** 3 - (y - f)


def _make_custom():
    return CustomLoss(_quartic_loss, _quartic_grad, name="quartic")


def _problem(loss, rng, n=N, scale=1.0):
    """Random (y, raw, direction, weights) suited to ``loss``."""
    k = loss.n_outputs
    if isinstance(loss, LogLoss):
        y = (rng.uniform(size=n) < 0.4).astype(float)
    elif isinstance(loss, MultinomialLoss):
        y = rng.integers(0, k, n).astype(float)
    elif isinstance(loss, PoissonLoss):
        y = rng.poisson(2.0, n).astype(float)
    else:
        y = scale * rng.normal(size=n)
    raw = scale * rng.normal(size=(n, k))
    d = scale * rng.normal(size=(n, k))
    w = rng.uniform(0.2, 2.0, n)
    return y, raw, d, w


def _all_losses():
    return [
        SquaredError(),
        AbsoluteError(),
        HuberLoss(),
        HuberLoss(delta=0.7),
        QuantileLoss(),
        QuantileLoss(alpha=0.2),
        PoissonLoss(),
        LogLoss(),
        MultinomialLoss(3),
        _make_custom(),
    ]


LOSS_IDS = [
    "squared",
    "absolute",
    "huber",
    "huber_fixed",
    "quantile",
    "quantile_low",
    "poisson",
    "log",
    "multinomial",
    "custom",
]


@pytest.fixture(params=range(len(LOSS_IDS)), ids=LOSS_IDS)
def loss(request):
    return _all_losses()[request.param]


# ---------------------------------------------------------------- gradients / hessians


def test_gradient_matches_finite_differences(loss):
    rng = np.random.default_rng(0)
    y, raw, _, _ = _problem(loss, rng)
    if isinstance(loss, HuberLoss):
        loss.update_delta(y, raw)
    if isinstance(loss, AbsoluteError | QuantileLoss):
        # keep away from the kink at r = 0
        raw = raw + np.where(np.abs(y[:, None] - raw) < 1e-3, 0.1, 0.0)
    g = loss.gradient(y, raw)
    assert g.shape == raw.shape
    h = 1e-6
    fd = np.empty_like(raw)
    for k in range(raw.shape[1]):
        e = np.zeros_like(raw)
        e[:, k] = h
        fd[:, k] = (loss.per_sample_loss(y, raw + e) - loss.per_sample_loss(y, raw - e)) / (2 * h)
    np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(loss.negative_gradient(y, raw), -g)


@pytest.mark.parametrize(
    "loss_obj", [SquaredError(), LogLoss(), MultinomialLoss(4), HuberLoss(delta=0.5)]
)
def test_hessian_matches_finite_differences(loss_obj):
    rng = np.random.default_rng(1)
    y, raw, _, _ = _problem(loss_obj, rng)
    if isinstance(loss_obj, HuberLoss):
        r = np.abs(y[:, None] - raw)
        raw = np.where(np.abs(r - 0.5) < 1e-3, raw + 0.01, raw)
    hess = loss_obj.hessian(y, raw)
    h = 1e-6
    fd = np.empty_like(raw)
    for k in range(raw.shape[1]):
        e = np.zeros_like(raw)
        e[:, k] = h
        fd[:, k] = (loss_obj.gradient(y, raw + e)[:, k] - loss_obj.gradient(y, raw - e)[:, k]) / (
            2 * h
        )
    np.testing.assert_allclose(hess, fd, rtol=1e-5, atol=1e-6)


def test_hessian_none_for_nonsmooth_and_custom():
    y = np.zeros(3)
    raw = np.ones((3, 1))
    assert AbsoluteError().hessian(y, raw) is None
    assert _make_custom().hessian(y, raw) is None


def test_loss_values_known():
    y = np.array([0.0, 1.0])
    raw = np.array([[1.0], [1.0]])
    assert SquaredError().loss(y, raw) == pytest.approx(0.25)
    assert AbsoluteError().loss(y, raw, [3.0, 1.0]) == pytest.approx(0.75)
    huber = HuberLoss(delta=0.5)
    assert huber.loss(np.array([0.0]), np.array([[2.0]])) == pytest.approx(0.5 * (2 - 0.25))
    ll = LogLoss().loss(np.array([1.0]), np.array([[0.0]]))
    assert ll == pytest.approx(np.log(2))
    ml = MultinomialLoss(3).loss(np.array([2]), np.zeros((1, 3)))
    assert ml == pytest.approx(np.log(3))


# ---------------------------------------------------------------- initial prediction


@pytest.mark.parametrize("weighted", [False, True])
def test_init_minimises_loss_among_constants(loss, weighted):
    rng = np.random.default_rng(2)
    y, _, _, w = _problem(loss, rng)
    sw = w if weighted else None
    c = loss.init_raw_prediction(y, sw)
    assert c.shape == (loss.n_outputs,)
    assert np.all(np.isfinite(c))
    n = y.size
    best = loss.loss(y, np.tile(c, (n, 1)), sw)
    # perturbations of the constant along every coordinate and random directions
    for k in range(loss.n_outputs):
        for delta in np.linspace(-2, 2, 81):
            if delta == 0:
                continue
            c2 = c.copy()
            c2[k] += delta
            assert loss.loss(y, np.tile(c2, (n, 1)), sw) >= best - 1e-10
    for _ in range(20):
        c2 = c + 0.05 * rng.normal(size=c.shape)
        assert loss.loss(y, np.tile(c2, (n, 1)), sw) >= best - 1e-10


def test_init_values_closed_form():
    y = np.array([1.0, 2.0, 4.0, 10.0])
    w = np.array([1.0, 1.0, 1.0, 5.0])
    assert SquaredError().init_raw_prediction(y, w)[0] == pytest.approx(np.average(y, weights=w))
    assert AbsoluteError().init_raw_prediction(y, w)[0] == 10.0
    assert AbsoluteError().init_raw_prediction(y)[0] == 2.0
    yb = np.array([0, 1, 1, 1])
    assert LogLoss().init_raw_prediction(yb)[0] == pytest.approx(np.log(3))
    ym = np.array([0, 1, 1, 2])
    np.testing.assert_allclose(
        MultinomialLoss(3).init_raw_prediction(ym), np.log([0.25, 0.5, 0.25])
    )


def test_init_clipped_for_degenerate_targets():
    c = LogLoss().init_raw_prediction(np.ones(5))
    assert np.isfinite(c[0])
    assert c[0] > 30
    c = LogLoss().init_raw_prediction(np.zeros(5))
    assert np.isfinite(c[0])
    assert c[0] < -30
    m = MultinomialLoss(3).init_raw_prediction(np.zeros(4))
    assert np.all(np.isfinite(m))


def test_multinomial_infers_n_classes():
    loss = MultinomialLoss()
    assert loss.n_classes is None
    loss.init_raw_prediction(np.array([0, 2, 1, 2]))
    assert loss.n_classes == 3
    assert loss.n_outputs == 3
    single = MultinomialLoss()
    single.init_raw_prediction(np.array([0, 0]))
    assert single.n_classes == 2


def test_custom_init_fn_used_and_validated():
    custom = CustomLoss(_quartic_loss, _quartic_grad, init_fn=lambda y, w: 7.0)
    assert custom.init_raw_prediction(np.zeros(3))[0] == 7.0
    seen = {}

    def init_fn(y, w):
        seen["w"] = w
        return np.array([1.5])

    custom = CustomLoss(_quartic_loss, _quartic_grad, init_fn=init_fn)
    assert custom.init_raw_prediction(np.zeros(3))[0] == 1.5
    np.testing.assert_array_equal(seen["w"], np.ones(3))
    bad = CustomLoss(_quartic_loss, _quartic_grad, init_fn=lambda y, w: [1.0, 2.0])
    with pytest.raises(ValueError, match="one finite number"):
        bad.init_raw_prediction(np.zeros(3))
    bad = CustomLoss(_quartic_loss, _quartic_grad, init_fn=lambda y, w: np.nan)
    with pytest.raises(ValueError, match="one finite number"):
        bad.init_raw_prediction(np.zeros(3))


# ---------------------------------------------------------------- line search


def _phi(loss, y, raw, d, w, steps):
    return loss.loss(y, raw + d * np.asarray(steps), w)


@pytest.mark.parametrize("seed", range(8))
def test_line_search_optimal_and_monotone(loss, seed):
    rng = np.random.default_rng(100 + seed)
    y, raw, d, w = _problem(loss, rng, scale=1.0 + seed)
    if isinstance(loss, HuberLoss):
        loss.negative_gradient(y, raw, w)
    steps = loss.line_search(y, raw, d, w)
    assert steps.shape == (loss.n_outputs,)
    assert np.all(np.isfinite(steps))
    f0 = loss.loss(y, raw, w)
    f_star = _phi(loss, y, raw, d, w, steps)
    assert f_star <= f0 + 1e-12
    if loss.n_outputs == 1:
        grid = np.linspace(-6, 6, 4001) * (abs(steps[0]) + 1)
        f_grid = min(_phi(loss, y, raw, d, w, [g]) for g in grid)
        ref = minimize_scalar(lambda g: _phi(loss, y, raw, d, w, [g]), bracket=(-1.0, 1.0))
        assert f_star <= f_grid + 1e-9
        assert f_star <= ref.fun + 1e-9
    else:
        # The last class is optimised with all other steps fixed: no change of its step
        # alone can improve the loss after the sweep.
        k = loss.n_outputs - 1
        grid = np.linspace(-6, 6, 2001) * (abs(steps[k]) + 1)
        best = f_star
        for g in grid:
            s2 = steps.copy()
            s2[k] = g
            best = min(best, _phi(loss, y, raw, d, w, s2))
        assert f_star <= best + 1e-9


def test_squared_error_line_search_closed_form():
    rng = np.random.default_rng(3)
    y, raw, d, w = _problem(SquaredError(), rng)
    r = y - raw[:, 0]
    expected = np.sum(w * d[:, 0] * r) / np.sum(w * d[:, 0] ** 2)
    np.testing.assert_allclose(SquaredError().line_search(y, raw, d, w), [expected])


def test_absolute_line_search_exact_weighted_median():
    y = np.array([1.0, 2.0, 3.0])
    raw = np.zeros((3, 1))
    d = np.array([[1.0], [1.0], [0.0]])
    assert AbsoluteError().line_search(y, raw, d)[0] == 1.0
    assert AbsoluteError().line_search(y, raw, d, [1.0, 3.0, 1.0])[0] == 2.0


def test_line_search_zero_direction(loss):
    rng = np.random.default_rng(4)
    y, raw, _, w = _problem(loss, rng)
    zero = np.zeros_like(raw)
    np.testing.assert_array_equal(loss.line_search(y, raw, zero, w), np.zeros(loss.n_outputs))
    # direction non-zero only where the weight is zero
    d = np.zeros_like(raw)
    d[0] = 1.0
    w2 = w.copy()
    w2[0] = 0.0
    np.testing.assert_array_equal(loss.line_search(y, raw, d, w2), np.zeros(loss.n_outputs))


def test_line_search_returns_zero_at_optimum():
    y = np.array([0.0, 1.0, 1.0, 0.0])
    raw = np.zeros((4, 1))
    d = np.ones((4, 1))  # gradient is orthogonal to the direction
    assert LogLoss().line_search(y, raw, d)[0] == 0.0


def test_log_loss_separable_step_is_capped():
    y = np.array([0.0, 1.0])
    d = np.array([[-2.0], [2.0]])
    step = LogLoss().line_search(y, np.zeros((2, 1)), d)
    assert step[0] == pytest.approx(LogLoss.max_step / 2.0)
    step = MultinomialLoss(2).line_search(y, np.zeros((2, 2)), np.array([[1.0, -1], [-1, 1]]))
    assert np.all(np.isfinite(step))
    assert np.all(step > 0)


def test_minimize_1d_unbounded_function_stays_finite():
    t = _minimize_1d(lambda g: -g, slope=-1.0, curvature=None, max_step=np.inf)
    assert np.isfinite(t)
    assert t > 1e18
    assert _minimize_1d(lambda g: g * g, slope=np.nan, curvature=None, max_step=1.0) == 0.0


def test_minimize_1d_nonconvex_never_increases():
    def phi(g):
        return np.sin(5 * g) + 0.1 * g * g

    t = _minimize_1d(phi, slope=5.0, curvature=-1.0, max_step=np.inf)
    assert phi(t) <= phi(0.0)


def test_guard_rejects_increasing_step():
    y = np.array([1.0])
    raw = np.array([[1.0]])
    d = np.array([[1.0]])
    assert losses_mod._guard_step(SquaredError(), y, raw, d, np.ones(1), 5.0) == 0.0
    assert losses_mod._guard_step(SquaredError(), y, raw, d, np.ones(1), np.inf) == 0.0
    assert losses_mod._guard_step(SquaredError(), y, raw, d, np.ones(1), 0.0) == 0.0


def test_custom_loss_line_search_matches_scipy():
    rng = np.random.default_rng(5)
    custom = _make_custom()
    y, raw, d, w = _problem(custom, rng)
    step = custom.line_search(y, raw, d, w)[0]
    ref = minimize_scalar(lambda g: custom.loss(y, raw + g * d, w))
    assert custom.loss(y, raw + step * d, w) <= ref.fun + 1e-10


# ---------------------------------------------------------------- weights


@pytest.mark.parametrize("seed", range(3))
def test_weighted_equals_replicated(loss, seed):
    rng = np.random.default_rng(200 + seed)
    y, raw, d, _ = _problem(loss, rng, n=15)
    counts = rng.integers(0, 4, y.size)
    counts[0] = max(counts[0], 1)
    idx = np.repeat(np.arange(y.size), counts)
    w = counts.astype(float)
    loss_rep = copy.deepcopy(loss)
    if isinstance(loss, HuberLoss):
        loss_rep = HuberLoss(delta=loss.delta)
        assert loss.update_delta(y, raw, w) == loss_rep.update_delta(y[idx], raw[idx])
    assert loss.loss(y, raw, w) == pytest.approx(loss_rep.loss(y[idx], raw[idx]), rel=1e-12)
    np.testing.assert_allclose(
        loss.init_raw_prediction(y, w), loss_rep.init_raw_prediction(y[idx]), rtol=1e-7, atol=1e-9
    )
    if isinstance(loss, HuberLoss):
        loss.update_delta(y, raw, w)
        loss_rep.update_delta(y[idx], raw[idx])
    s_w = loss.line_search(y, raw, d, w)
    s_r = loss_rep.line_search(y[idx], raw[idx], d[idx])
    f_w = loss.loss(y, raw + d * s_w, w)
    f_r = loss_rep.loss(y[idx], raw[idx] + d[idx] * s_r)
    assert f_w == pytest.approx(f_r, rel=1e-8, abs=1e-12)


@pytest.mark.skipif(
    Version(np.__version__) < Version("2.1.3"),
    reason="np.quantile(weights=) gives a different zero-weight answer before numpy 2.1.3",
)
def test_weighted_quantile_matches_numpy():
    rng = np.random.default_rng(6)
    for _ in range(20):
        v = rng.normal(size=11)
        w = rng.integers(0, 4, 11).astype(float)
        w[0] += 1
        for q in (0.0, 0.1, 0.5, 0.9, 1.0):
            ref = np.quantile(np.repeat(v, w.astype(int)), q, method="inverted_cdf")
            assert _weighted_quantile(v, w, q) == ref
            ref_w = np.quantile(v, q, weights=w, method="inverted_cdf")
            assert _weighted_quantile(v, w, q) == ref_w


@pytest.mark.skipif(
    Version(np.__version__) < Version("2.0.0"),
    reason="np.quantile(weights=) was added in numpy 2.0",
)
def test_huber_delta_is_weighted_alpha_quantile():
    rng = np.random.default_rng(7)
    y = rng.normal(size=30)
    raw = np.zeros((30, 1))
    w = rng.integers(1, 4, 30).astype(float)
    loss = HuberLoss(alpha=0.8)
    loss.negative_gradient(y, raw, w)
    expected = np.quantile(np.abs(y), 0.8, weights=w, method="inverted_cdf")
    assert loss.delta_ == expected
    # loss, gradient and line search keep delta_ fixed
    loss.loss(y, raw + 1.0)
    loss.gradient(y, raw + 1.0)
    loss.line_search(y, raw, np.ones((30, 1)))
    assert loss.delta_ == expected
    fixed = HuberLoss(delta=0.3)
    fixed.negative_gradient(y, raw, w)
    assert fixed.delta_ == 0.3
    lazy = HuberLoss()
    assert lazy.delta_ is None
    lazy.loss(y, raw)
    assert lazy.delta_ == np.quantile(np.abs(y), 0.9, method="inverted_cdf")


# ---------------------------------------------------------------- stability


@pytest.mark.parametrize("scale", [1e2, 1e3])
def test_classification_losses_stable_at_extremes(scale):
    y = np.array([0.0, 1.0, 0.0, 1.0])
    raw = np.array([[scale], [-scale], [-scale], [scale]])
    ll = LogLoss()
    np.testing.assert_allclose(ll.per_sample_loss(y, raw), [scale, scale, 0.0, 0.0], atol=1e-12)
    assert np.all(np.isfinite(ll.gradient(y, raw)))
    assert np.all(np.isfinite(ll.hessian(y, raw)))
    np.testing.assert_allclose(ll.predict_proba(raw).sum(axis=1), 1.0)
    lp = ll.predict_log_proba(raw)
    assert np.all(np.isfinite(lp))
    np.testing.assert_allclose(lp[0], [-scale, 0.0], atol=1e-12)
    assert np.all(np.isfinite(ll.line_search(y, raw, np.ones((4, 1)))))

    ml = MultinomialLoss(3)
    yk = np.array([0, 1, 2, 0])
    rk = np.array([[scale, -scale, 0], [-scale, scale, 0], [scale, 0, -scale], [-scale, 0, 0]])
    vals = ml.per_sample_loss(yk, rk)
    np.testing.assert_allclose(vals[:2], 0.0, atol=1e-12)
    assert vals[2] == pytest.approx(2 * scale)
    assert np.all(np.isfinite(vals))
    assert np.all(np.isfinite(ml.gradient(yk, rk)))
    assert np.all(np.isfinite(ml.predict_log_proba(rk)))
    np.testing.assert_allclose(ml.predict_proba(rk).sum(axis=1), 1.0)
    assert np.all(np.isfinite(ml.line_search(yk, rk, np.ones((4, 3)))))


def test_predict_proba_values():
    p = LogLoss().predict_proba(np.array([[0.0], [np.log(3)]]))
    np.testing.assert_allclose(p, [[0.5, 0.5], [0.25, 0.75]])
    np.testing.assert_allclose(LogLoss().predict_log_proba(np.zeros((1, 1))), np.log([[0.5, 0.5]]))
    np.testing.assert_allclose(
        MultinomialLoss(2).predict_log_proba(np.zeros((1, 2))), np.log([[0.5, 0.5]])
    )


def test_regression_loss_has_no_proba():
    with pytest.raises(NotImplementedError, match="not a classification loss"):
        SquaredError().predict_proba(np.zeros((2, 1)))


def test_base_predict_log_proba_generic():
    out = BaseLoss.predict_log_proba(LogLoss(), np.array([[0.0]]))
    np.testing.assert_allclose(out, np.log([[0.5, 0.5]]))


# ---------------------------------------------------------------- errors and factory


def test_shape_and_weight_errors():
    loss = SquaredError()
    with pytest.raises(ValueError, match="one-dimensional"):
        loss.loss(np.zeros((2, 2)), np.zeros((2, 1)))
    with pytest.raises(ValueError, match=r"shape \(n_samples, n_outputs\)"):
        loss.loss(np.zeros(3), np.zeros((2, 1)))
    with pytest.raises(ValueError, match="sample_weight must have shape"):
        loss.loss(np.zeros(2), np.zeros(2), [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        loss.loss(np.zeros(2), np.zeros(2), [1.0, -1.0])
    with pytest.raises(ValueError, match="positive sum"):
        loss.loss(np.zeros(2), np.zeros(2), [0.0, 0.0])
    with pytest.raises(ValueError, match="direction contains NaN"):
        loss.line_search(np.zeros(2), np.zeros(2), [np.nan, 1.0])
    assert loss.loss(np.zeros((2, 1)), np.zeros(2)) == 0.0


def test_classification_target_errors():
    with pytest.raises(ValueError, match="only the class indices 0 and 1"):
        LogLoss().init_raw_prediction(np.array([0.0, 2.0]))
    ml = MultinomialLoss(2)
    with pytest.raises(ValueError, match=r"integer class indices in \[0, 1\]"):
        ml.loss(np.array([0, 2]), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="integer class indices"):
        ml.loss(np.array([0.5, 1]), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="n_classes is not set"):
        MultinomialLoss().loss(np.array([0, 1]), np.zeros((2, 1)))
    with pytest.raises(ValueError, match="Cannot infer n_classes"):
        MultinomialLoss().init_raw_prediction(np.array([-1.0, 0.0]))
    with pytest.raises(ValueError, match="at least 2"):
        MultinomialLoss(1)
    with pytest.raises(TypeError, match="must be an int"):
        MultinomialLoss(2.0)


def test_huber_parameter_errors():
    with pytest.raises(ValueError, match="alpha"):
        HuberLoss(alpha=1.0)
    with pytest.raises(ValueError, match="delta"):
        HuberLoss(delta=0.0)
    with pytest.raises(ValueError, match="delta"):
        HuberLoss(delta=np.inf)


def test_custom_loss_validation():
    with pytest.raises(TypeError, match="loss_fn must be callable"):
        CustomLoss(1.0, _quartic_grad)
    with pytest.raises(TypeError, match="gradient_fn must be callable"):
        CustomLoss(_quartic_loss, None)
    with pytest.raises(TypeError, match="init_fn"):
        CustomLoss(_quartic_loss, _quartic_grad, init_fn=3)
    with pytest.raises(TypeError, match="name"):
        CustomLoss(_quartic_loss, _quartic_grad, name=3)
    y = np.zeros(4)
    raw = np.zeros((4, 1))
    scalar = CustomLoss(lambda y, f: 1.0, _quartic_grad, name="scalar")
    with pytest.raises(ValueError, match=r"loss_fn of loss 'scalar' must return an array of shape"):
        scalar.loss(y, raw)
    two_d = CustomLoss(_quartic_loss, lambda y, f: np.zeros((4, 1)))
    with pytest.raises(ValueError, match=r"gradient_fn .* shape \(4,\)"):
        two_d.gradient(y, raw)
    nonfinite = CustomLoss(lambda y, f: np.full_like(y, np.nan), _quartic_grad)
    with pytest.raises(ValueError, match="NaN or infinity"):
        nonfinite.loss(y, raw)
    text = CustomLoss(lambda y, f: ["a"] * len(y), _quartic_grad)
    with pytest.raises(ValueError, match="numeric array"):
        text.loss(y, raw)
    seen = {}

    def spy(yy, f):
        seen["shapes"] = (yy.shape, f.shape)
        f[:] = 99.0
        return np.zeros_like(yy)

    CustomLoss(spy, _quartic_grad).loss(y, raw)
    assert seen["shapes"] == ((4,), (4,))
    assert np.all(raw == 0)


def test_get_loss():
    assert isinstance(get_loss("squared_error", classification=False), SquaredError)
    assert isinstance(get_loss("absolute_error", classification=False), AbsoluteError)
    assert isinstance(get_loss("huber", classification=False), HuberLoss)
    assert isinstance(get_loss("log_loss", classification=True), LogLoss)
    assert isinstance(get_loss("log_loss", classification=True, n_classes=2), LogLoss)
    multi = get_loss("log_loss", classification=True, n_classes=4)
    assert isinstance(multi, MultinomialLoss)
    assert multi.n_outputs == 4
    user = HuberLoss(alpha=0.5)
    copied = get_loss(user, classification=False)
    assert copied is not user
    assert isinstance(copied, HuberLoss)
    assert copied.alpha == 0.5
    assert get_loss(MultinomialLoss(), classification=True, n_classes=5).n_outputs == 5
    assert isinstance(get_loss(LogLoss(), classification=True, n_classes=2), LogLoss)
    with pytest.raises(ValueError, match="Unknown regression loss 'foo'"):
        get_loss("foo", classification=False)
    with pytest.raises(ValueError, match="Unknown classification loss 'foo'"):
        get_loss("foo", classification=True)
    with pytest.raises(ValueError, match="is a classification loss; use QNNBoostClassifier"):
        get_loss("log_loss", classification=False)
    with pytest.raises(ValueError, match="is a regression loss"):
        get_loss("huber", classification=True)
    with pytest.raises(ValueError, match="cannot be used for classification"):
        get_loss(SquaredError(), classification=True)
    with pytest.raises(ValueError, match="cannot be used for regression"):
        get_loss(LogLoss(), classification=False)
    with pytest.raises(ValueError, match="binary loss but y has 3 classes"):
        get_loss(LogLoss(), classification=True, n_classes=3)
    with pytest.raises(TypeError, match=r"string or a qascade\.losses\.BaseLoss"):
        get_loss(3, classification=False)


def test_reprs():
    assert repr(SquaredError()) == "SquaredError()"
    assert repr(HuberLoss()) == "HuberLoss(alpha=0.9, delta=None)"
    assert repr(MultinomialLoss(3)) == "MultinomialLoss(n_classes=3)"
    assert repr(_make_custom()) == "CustomLoss(name='quartic')"


def test_docstring_examples():
    result = doctest.testmod(losses_mod, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert result.attempted > 0
    assert result.failed == 0


# ---------------------------------------------------------------- quantile and Poisson


def test_quantile_loss_values_and_errors():
    loss = QuantileLoss(alpha=0.8)
    y = np.array([1.0, 1.0])
    raw = np.array([[0.0], [2.0]])
    np.testing.assert_allclose(loss.per_sample_loss(y, raw), [0.8, 0.2])
    np.testing.assert_allclose(loss.negative_gradient(y, raw).ravel(), [0.8, -0.2])
    assert loss.gradient(y, np.ones((2, 1))).tolist() == [[0.0], [0.0]]
    for bad in (0.0, 1.0, -0.1, "a"):
        with pytest.raises(ValueError, match="alpha"):
            QuantileLoss(alpha=bad)
    assert repr(loss) == "QuantileLoss(alpha=0.8)"


def test_quantile_init_is_weighted_quantile():
    y = np.arange(10.0)
    assert QuantileLoss(0.9).init_raw_prediction(y)[0] == 8.0
    assert QuantileLoss(0.5).init_raw_prediction(y)[0] == AbsoluteError().init_raw_prediction(y)[0]
    w = np.array([1.0] * 9 + [100.0])
    assert QuantileLoss(0.5).init_raw_prediction(y, w)[0] == 9.0


def test_quantile_line_search_exact_for_mixed_direction_signs():
    rng = np.random.default_rng(3)
    y, raw, d, w = _problem(QuantileLoss(0.3), rng)
    loss = QuantileLoss(0.3)
    step = loss.line_search(y, raw, d, w)[0]
    grid = step + np.linspace(-0.5, 0.5, 2001)
    values = [loss.loss(y, raw + g * d, w) for g in grid]
    assert loss.loss(y, raw + step * d, w) <= min(values) + 1e-12


def test_quantile_alpha_half_is_half_absolute_error():
    rng = np.random.default_rng(4)
    y, raw, d, w = _problem(AbsoluteError(), rng)
    q, a = QuantileLoss(0.5), AbsoluteError()
    np.testing.assert_allclose(q.per_sample_loss(y, raw), 0.5 * a.per_sample_loss(y, raw))
    np.testing.assert_allclose(q.line_search(y, raw, d, w), a.line_search(y, raw, d, w))


def test_poisson_loss_known_values_and_link():
    loss = PoissonLoss()
    y = np.array([0.0, 2.0])
    raw = np.log(np.array([[1.5], [2.0]]))
    np.testing.assert_allclose(loss.per_sample_loss(y, raw), [1.5, 0.0], atol=1e-12)
    np.testing.assert_allclose(loss.negative_gradient(y, raw).ravel(), [-1.5, 0.0], atol=1e-12)
    np.testing.assert_allclose(loss.inverse_link(raw).ravel(), [1.5, 2.0])
    assert loss.init_raw_prediction(np.array([1.0, 3.0]))[0] == pytest.approx(np.log(2.0))
    assert loss.init_raw_prediction(y, [3.0, 1.0])[0] == pytest.approx(np.log(0.5))


def test_poisson_matches_sklearn_half_poisson_loss():
    from sklearn._loss.loss import HalfPoissonLoss

    rng = np.random.default_rng(5)
    y = rng.poisson(3.0, 30).astype(float)
    raw = rng.normal(size=30)
    ours = PoissonLoss().per_sample_loss(y, raw.reshape(-1, 1))
    theirs = HalfPoissonLoss().loss(y_true=y, raw_prediction=raw)
    # scikit-learn drops the term that does not depend on the prediction
    from scipy.special import xlogy

    np.testing.assert_allclose(ours - (xlogy(y, y) - y), theirs)
    np.testing.assert_allclose(
        PoissonLoss().gradient(y, raw.reshape(-1, 1)).ravel(),
        HalfPoissonLoss().gradient(y_true=y, raw_prediction=raw),
    )


def test_poisson_invalid_targets():
    loss = PoissonLoss()
    with pytest.raises(ValueError, match="non-negative"):
        loss.init_raw_prediction(np.array([1.0, -1.0]))
    with pytest.raises(ValueError, match="non-negative"):
        loss.per_sample_loss(np.array([np.nan]), np.zeros((1, 1)))
    with pytest.raises(ValueError, match="positive"):
        loss.init_raw_prediction(np.zeros(3))
    with pytest.raises(ValueError, match="positive"):
        loss.init_raw_prediction(np.array([0.0, 1.0]), [1.0, 0.0])


def test_identity_inverse_link_returns_raw():
    raw = np.ones((3, 1))
    for loss in (SquaredError(), AbsoluteError(), HuberLoss(), QuantileLoss()):
        assert loss.inverse_link(raw) is raw


def test_get_loss_quantile_and_poisson():
    assert isinstance(get_loss("quantile", classification=False), QuantileLoss)
    assert get_loss("quantile", classification=False).alpha == 0.9
    assert isinstance(get_loss("poisson", classification=False), PoissonLoss)
    with pytest.raises(ValueError, match="regression loss"):
        get_loss("poisson", classification=True)
