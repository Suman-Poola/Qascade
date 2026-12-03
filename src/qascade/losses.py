"""Loss functions for functional gradient boosting.

Every loss works on *raw predictions* of shape ``(n_samples, n_outputs)``. ``n_outputs`` is 1
for all losses except :class:`MultinomialLoss`, where it equals the number of classes. The
booster fits one weak learner per output column and stage.

The conventions follow :mod:`sklearn._loss` and :class:`sklearn.ensemble.GradientBoostingRegressor`
so that results can be compared one to one:

* :class:`SquaredError` is the *half* squared error ``(y - f)**2 / 2``; its negative gradient is
  the plain residual ``y - f``.
* :class:`LogLoss` and :class:`MultinomialLoss` are the (natural-log) binomial and multinomial
  negative log-likelihoods of the log-odds / class scores.
* :class:`HuberLoss` recomputes its threshold from the residuals at every boosting stage, as
  scikit-learn does.

All losses are pure NumPy/SciPy and are numerically stable for raw predictions up to at least
``|raw| = 1e3``.
"""

from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_softmax, logsumexp, softmax, xlogy

__all__ = [
    "AbsoluteError",
    "BaseLoss",
    "CustomLoss",
    "HuberLoss",
    "LogLoss",
    "MultinomialLoss",
    "PoissonLoss",
    "QuantileLoss",
    "SquaredError",
    "get_loss",
]

FloatArray = NDArray[np.float64]

#: Probability clip used for the initial log-odds / log-priors.
_PROBA_EPS = float(np.finfo(np.float64).eps)
#: Maximum number of step doublings when bracketing a line-search minimum.
_MAX_EXPANSIONS = 64


# --------------------------------------------------------------------------------------------
# Small validated-array helpers
# --------------------------------------------------------------------------------------------


def _as_1d(y: ArrayLike, name: str = "y") -> FloatArray:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got an array of shape {arr.shape}.")
    return arr


def _as_raw(raw: ArrayLike, n_samples: int, n_outputs: int, name: str = "raw") -> FloatArray:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1 and n_outputs == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape != (n_samples, n_outputs):
        raise ValueError(
            f"{name} must have shape (n_samples, n_outputs) = ({n_samples}, {n_outputs}); "
            f"got shape {arr.shape}."
        )
    return arr


def _as_weights(sample_weight: ArrayLike | None, n_samples: int) -> FloatArray:
    if sample_weight is None:
        return np.ones(n_samples, dtype=np.float64)
    w = np.asarray(sample_weight, dtype=np.float64)
    if w.shape != (n_samples,):
        raise ValueError(f"sample_weight must have shape ({n_samples},); got shape {w.shape}.")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("sample_weight must be finite and non-negative.")
    if not w.sum() > 0:
        raise ValueError("sample_weight must have a positive sum.")
    return w


def _weighted_mean(values: FloatArray, w: FloatArray) -> float:
    return float(np.dot(w, values) / w.sum())


def _weighted_quantile(values: FloatArray, w: FloatArray, q: float) -> float:
    """Weighted ``q``-quantile with the inverted-CDF rule.

    Returns the smallest value ``v`` such that the total weight of the samples ``<= v`` is at
    least ``q`` times the total weight. Samples with zero weight are ignored. With unit (or
    integer) weights this equals ``numpy.quantile(..., method="inverted_cdf")`` on the
    (replicated) samples, and it is the rule used by scikit-learn's ``_weighted_percentile``.
    """
    mask = w > 0
    v = values[mask]
    ww = w[mask]
    order = np.argsort(v, kind="stable")
    v = v[order]
    cum = np.cumsum(ww[order])
    idx = int(np.searchsorted(cum, q * cum[-1], side="left"))
    return float(v[min(idx, v.size - 1)])


def _minimize_1d(
    phi: Callable[[float], float],
    slope: float,
    curvature: float | None,
    max_step: float,
) -> float:
    """Safeguarded minimisation of ``phi(t)`` starting at ``t = 0``.

    ``slope`` is ``phi'(0)`` and ``curvature`` an estimate of ``phi''(0)`` (or ``None``). The
    search moves in the descent direction: it takes a Newton step (or a unit step when no
    positive curvature is known) as first trial, doubles it until the function stops
    decreasing (at most ``_MAX_EXPANSIONS`` times, never beyond ``max_step``), then runs a
    bounded Brent search on the bracket. The returned step is the best of all points
    evaluated, including ``t = 0``, so ``phi(result) <= phi(0)`` always holds and the result is
    finite.
    """
    if not math.isfinite(slope) or slope == 0.0:
        return 0.0
    sign = -1.0 if slope > 0 else 1.0

    def f(t: float) -> float:
        return phi(sign * t)

    f0 = phi(0.0)
    if curvature is not None and math.isfinite(curvature) and curvature > 0:
        t1 = min(abs(slope) / curvature, max_step)
    else:
        t1 = min(1.0, max_step)
    best_t, best_f = 0.0, f0
    f1 = f(t1)
    if f1 < best_f:
        best_t, best_f = t1, f1
    if f1 < f0:
        # Expand until the function stops decreasing: then [lo, hi] brackets a minimum.
        lo, mid, f_mid = 0.0, t1, f1
        hi = math.nan
        for _ in range(_MAX_EXPANSIONS):
            if mid >= max_step:
                break
            trial = min(2.0 * mid, max_step)
            f_trial = f(trial)
            if f_trial < best_f:
                best_t, best_f = trial, f_trial
            if f_trial >= f_mid:
                hi = trial
                break
            lo, mid, f_mid = mid, trial, f_trial
        if math.isnan(hi):
            # Still decreasing at the step cap (or after all expansions): take the best point.
            return sign * best_t
    else:
        lo, hi = 0.0, t1
    res = minimize_scalar(
        f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12 * hi, "maxiter": 500}
    )
    t_res, f_res = float(res.x), float(res.fun)
    if math.isfinite(t_res) and f_res < best_f:
        best_t = t_res
    return sign * best_t


# --------------------------------------------------------------------------------------------
# Base class
# --------------------------------------------------------------------------------------------


class BaseLoss(ABC):
    """Abstract base class of the boosting losses.

    A loss maps targets ``y`` of shape ``(n_samples,)`` and raw predictions ``raw`` of shape
    ``(n_samples, n_outputs)`` to per-sample losses. Subclasses implement
    :meth:`per_sample_loss`, :meth:`gradient` and :meth:`init_raw_prediction`; everything else
    has a generic implementation.

    Attributes
    ----------
    n_outputs : int
        Number of raw-prediction columns (``1`` except for :class:`MultinomialLoss`).
    is_classification : bool
        Whether ``y`` holds class indices and :meth:`predict_proba` is available.
    name : str
        Short name of the loss.
    max_step : float
        Upper bound on ``|step| * max_i |direction_i|`` in :meth:`line_search`, i.e. on the
        change of any raw prediction in one line-search step. ``inf`` for regression losses
        (their minimum along a non-zero direction is always attained); classification losses
        use a finite cap because on separable data the minimum lies at infinity.

    Examples
    --------
    >>> from qascade.losses import BaseLoss, LogLoss, SquaredError
    >>> isinstance(SquaredError(), BaseLoss), LogLoss().is_classification
    (True, True)
    """

    n_outputs: int = 1
    is_classification: bool = False
    name: str = "base"
    max_step: float = math.inf

    # ---- abstract interface ---------------------------------------------------------------

    @abstractmethod
    def per_sample_loss(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:
        """Loss of every sample.

        Parameters
        ----------
        y : array-like of shape (n_samples,)
            Targets (class indices for classification losses).
        raw : array-like of shape (n_samples, n_outputs)
            Raw predictions.

        Returns
        -------
        ndarray of shape (n_samples,)

        Examples
        --------
        >>> import numpy as np
        >>> from qascade.losses import SquaredError
        >>> y, raw = np.array([1.0, 2.0, 3.0]), np.array([[0.0], [2.0], [3.0]])
        >>> SquaredError().per_sample_loss(y, raw).tolist()
        [0.5, 0.0, 0.0]
        """

    @abstractmethod
    def gradient(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:
        """Compute the derivative of the per-sample loss with respect to the raw predictions.

        Parameters
        ----------
        y : array-like of shape (n_samples,)
            Targets.
        raw : array-like of shape (n_samples, n_outputs)
            Raw predictions.

        Returns
        -------
        ndarray of shape (n_samples, n_outputs)

        Examples
        --------
        >>> import numpy as np
        >>> from qascade.losses import SquaredError
        >>> y, raw = np.array([1.0, 2.0, 3.0]), np.array([[0.0], [2.0], [3.0]])
        >>> SquaredError().gradient(y, raw)[:, 0].tolist()
        [-1.0, 0.0, 0.0]
        """

    @abstractmethod
    def init_raw_prediction(
        self, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> FloatArray:
        """Constant raw prediction that minimises the weighted loss.

        Parameters
        ----------
        y : array-like of shape (n_samples,)
            Targets.
        sample_weight : array-like of shape (n_samples,), default=None
            Non-negative sample weights; ``None`` means unit weights.

        Returns
        -------
        ndarray of shape (n_outputs,)

        Examples
        --------
        >>> import numpy as np
        >>> from qascade.losses import LogLoss
        >>> LogLoss().init_raw_prediction(np.array([0, 0, 1])).shape
        (1,)
        """

    # ---- generic implementations ----------------------------------------------------------

    def loss(self, y: ArrayLike, raw: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        """Weighted mean of the per-sample losses.

        Parameters
        ----------
        y : array-like of shape (n_samples,)
            Targets.
        raw : array-like of shape (n_samples, n_outputs)
            Raw predictions.
        sample_weight : array-like of shape (n_samples,), default=None
            Non-negative weights with a positive sum.

        Returns
        -------
        float
            ``sum_i w_i * l_i / sum_i w_i``.

        Examples
        --------
        >>> import numpy as np
        >>> from qascade.losses import SquaredError
        >>> y, raw = np.array([1.0, 2.0, 3.0]), np.array([[0.0], [2.0], [3.0]])
        >>> round(float(SquaredError().loss(y, raw)), 3)
        0.167
        """
        y_arr = _as_1d(y)
        w = _as_weights(sample_weight, y_arr.size)
        return _weighted_mean(self.per_sample_loss(y_arr, raw), w)

    def negative_gradient(
        self, y: ArrayLike, raw: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> FloatArray:
        """Pseudo-residuals ``-dL/draw``, the regression targets of the next weak learners.

        Parameters
        ----------
        y : array-like of shape (n_samples,)
            Targets.
        raw : array-like of shape (n_samples, n_outputs)
            Current raw predictions.
        sample_weight : array-like of shape (n_samples,), default=None
            Only used by losses with data-dependent parameters (:class:`HuberLoss`).

        Returns
        -------
        ndarray of shape (n_samples, n_outputs)

        Examples
        --------
        >>> import numpy as np
        >>> from qascade.losses import SquaredError
        >>> y, raw = np.array([1.0, 2.0, 3.0]), np.array([[0.0], [2.0], [3.0]])
        >>> SquaredError().negative_gradient(y, raw)[:, 0].tolist()
        [1.0, 0.0, 0.0]
        """
        return -self.gradient(y, raw)

    def hessian(self, y: ArrayLike, raw: ArrayLike) -> FloatArray | None:
        """Diagonal second derivative of the per-sample loss, or ``None`` if not available.

        Parameters
        ----------
        y : array-like of shape (n_samples,)
            Targets.
        raw : array-like of shape (n_samples, n_outputs)
            Raw predictions.

        Returns
        -------
        ndarray of shape (n_samples, n_outputs) or None

        Examples
        --------
        >>> import numpy as np
        >>> from qascade.losses import SquaredError
        >>> y, raw = np.array([1.0, 2.0, 3.0]), np.array([[0.0], [2.0], [3.0]])
        >>> from qascade.losses import AbsoluteError
        >>> AbsoluteError().hessian(y, raw) is None
        True
        >>> SquaredError().hessian(y, raw).shape
        (3, 1)
        """
        return None

    def line_search(
        self,
        y: ArrayLike,
        raw: ArrayLike,
        direction: ArrayLike,
        sample_weight: ArrayLike | None = None,
    ) -> FloatArray:
        """Step per output column that minimises the loss along ``direction``.

        The generic implementation minimises, for each output column ``k`` in turn,
        ``g -> loss(y, raw + g * direction[:, k] e_k)`` with :func:`_minimize_1d` (a Newton or
        unit first step, step doubling to bracket the minimum, then bounded Brent). For several
        outputs the columns are processed sequentially and each search starts from the point
        reached by the previous columns (one cyclic coordinate-descent sweep), so the joint
        step never increases the loss.

        Parameters
        ----------
        y : array-like of shape (n_samples,)
            Targets.
        raw : array-like of shape (n_samples, n_outputs)
            Current raw predictions.
        direction : array-like of shape (n_samples, n_outputs)
            Search direction (the weak-learner outputs).
        sample_weight : array-like of shape (n_samples,), default=None
            Non-negative weights.

        Returns
        -------
        ndarray of shape (n_outputs,)
            Finite steps. A column whose direction is zero on every positively weighted sample
            gets step 0. ``loss(y, raw + direction * step)`` never exceeds ``loss(y, raw)``.

        Examples
        --------
        >>> import numpy as np
        >>> from qascade.losses import SquaredError
        >>> y, raw = np.array([1.0, 2.0, 3.0]), np.array([[0.0], [2.0], [3.0]])
        >>> steps = SquaredError().line_search(y, raw, np.ones((3, 1)))
        >>> round(float(steps[0]), 3)
        0.333
        """
        y_arr, current, d, w = self._line_search_inputs(y, raw, direction, sample_weight)
        n_out = current.shape[1]
        steps = np.zeros(n_out, dtype=np.float64)
        for k in range(n_out):
            dk = d[:, k]
            scale = float(np.max(np.abs(dk[w > 0]), initial=0.0))
            if scale == 0.0:
                continue
            base = current.copy()

            def phi(g: float, base: FloatArray = base, dk: FloatArray = dk, k: int = k) -> float:
                trial = base.copy()
                trial[:, k] += g * dk
                return _weighted_mean(self.per_sample_loss(y_arr, trial), w)

            grad = self.gradient(y_arr, current)[:, k]
            slope = _weighted_mean(grad * dk, w)
            hess = self.hessian(y_arr, current)
            curvature = None if hess is None else _weighted_mean(hess[:, k] * dk * dk, w)
            step = _minimize_1d(phi, slope, curvature, self.max_step / scale)
            if hess is not None and step != 0.0:
                step = self._newton_polish(y_arr, base, dk, w, k, step, phi, scale)
            steps[k] = step
            current[:, k] += step * dk
        return steps

    def _newton_polish(
        self,
        y: FloatArray,
        base: FloatArray,
        dk: FloatArray,
        w: FloatArray,
        k: int,
        step: float,
        phi: Callable[[float], float],
        scale: float,
    ) -> float:
        """Refine a bracketed step with up to three guarded Newton iterations.

        Brent's method stops at a relative step accuracy of about ``1.5e-8``; a Newton step
        from there is exact for piecewise-quadratic losses (Huber) and quadratically
        convergent for smooth ones. A Newton iterate is accepted only if it does not increase
        the loss and respects ``max_step``.
        """
        f_step = phi(step)
        for _ in range(3):
            trial = base.copy()
            trial[:, k] += step * dk
            hess = self.hessian(y, trial)
            assert hess is not None
            g1 = _weighted_mean(self.gradient(y, trial)[:, k] * dk, w)
            h1 = _weighted_mean(hess[:, k] * dk * dk, w)
            if not (h1 > 0 and math.isfinite(g1)) or g1 == 0.0:
                break
            new = step - g1 / h1
            if not math.isfinite(new) or abs(new) * scale > self.max_step:
                break
            f_new = phi(new)
            if not f_new <= f_step:
                break
            step, f_step = new, f_new
        return step

    def predict_proba(self, raw: ArrayLike) -> FloatArray:
        """Class probabilities from raw predictions (classification losses only).

        Parameters
        ----------
        raw : array-like of shape (n_samples, n_outputs)
            Raw predictions.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)

        Examples
        --------
        >>> import numpy as np
        >>> from qascade.losses import SquaredError
        >>> y, raw = np.array([1.0, 2.0, 3.0]), np.array([[0.0], [2.0], [3.0]])
        >>> try:
        ...     SquaredError().predict_proba(raw)
        ... except NotImplementedError as err:
        ...     print(err)
        SquaredError is not a classification loss.
        """
        raise NotImplementedError(f"{type(self).__name__} is not a classification loss.")

    def predict_log_proba(self, raw: ArrayLike) -> FloatArray:
        """Logarithm of :meth:`predict_proba`.

        Parameters
        ----------
        raw : array-like of shape (n_samples, n_outputs)
            Raw predictions.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)

        Examples
        --------
        >>> import numpy as np
        >>> from qascade.losses import LogLoss
        >>> LogLoss().predict_log_proba(np.array([[0.0], [2.0]])).shape
        (2, 2)
        """
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(raw))

    def inverse_link(self, raw: ArrayLike) -> FloatArray:
        """Map raw scores to predictions of ``y`` (regression losses).

        The identity for every loss except those with a link function (:class:`PoissonLoss`
        returns ``exp(raw)``). ``QNNBoostRegressor.predict`` and ``staged_predict`` apply it
        to the boosted raw score.

        Parameters
        ----------
        raw : array-like of shape (n_samples, n_outputs)
            Raw predictions.

        Returns
        -------
        ndarray of shape (n_samples, n_outputs)
            ``raw`` itself (not a copy) for the identity link.

        Examples
        --------
        >>> import numpy as np
        >>> from qascade.losses import SquaredError
        >>> y, raw = np.array([1.0, 2.0, 3.0]), np.array([[0.0], [2.0], [3.0]])
        >>> from qascade.losses import PoissonLoss
        >>> PoissonLoss().inverse_link(np.zeros((2, 1))).tolist()
        [[1.0], [1.0]]
        >>> SquaredError().inverse_link(raw) is raw
        True
        """
        return np.asarray(raw)

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    # ---- helpers --------------------------------------------------------------------------

    def _line_search_inputs(
        self,
        y: ArrayLike,
        raw: ArrayLike,
        direction: ArrayLike,
        sample_weight: ArrayLike | None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        y_arr = _as_1d(y)
        n = y_arr.size
        raw_arr = _as_raw(raw, n, self.n_outputs).copy()
        d = _as_raw(direction, n, self.n_outputs, name="direction")
        if not np.all(np.isfinite(d)):
            raise ValueError("direction contains NaN or infinity.")
        w = _as_weights(sample_weight, n)
        return y_arr, raw_arr, d, w


def _guard_step(
    loss: BaseLoss,
    y: FloatArray,
    raw: FloatArray,
    d: FloatArray,
    w: FloatArray,
    step: float,
) -> float:
    """Return ``step`` if it does not increase the loss (and is finite), else 0."""
    if not math.isfinite(step) or step == 0.0:
        return 0.0
    before = _weighted_mean(loss.per_sample_loss(y, raw), w)
    after = _weighted_mean(loss.per_sample_loss(y, raw + step * d), w)
    return step if after <= before else 0.0


# --------------------------------------------------------------------------------------------
# Regression losses
# --------------------------------------------------------------------------------------------


class SquaredError(BaseLoss):
    """Half squared error ``(y - raw)**2 / 2``.

    The negative gradient is the residual ``y - raw``, the initial prediction is the weighted
    mean and :meth:`line_search` is the exact weighted least-squares step
    ``sum w d r / sum w d**2``. This is scikit-learn's ``HalfSquaredError``.

    Examples
    --------
    >>> import numpy as np
    >>> from qascade.losses import SquaredError
    >>> loss = SquaredError()
    >>> y = np.array([1.0, 2.0, 3.0])
    >>> loss.init_raw_prediction(y)
    array([2.])
    >>> loss.negative_gradient(y, np.full((3, 1), 2.0)).ravel()
    array([-1.,  0.,  1.])
    """

    name = "squared_error"

    def per_sample_loss(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        r = y_arr - _as_raw(raw, y_arr.size, 1)[:, 0]
        return 0.5 * r * r

    def gradient(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        return _as_raw(raw, y_arr.size, 1) - y_arr[:, None]

    def negative_gradient(  # noqa: D102
        self, y: ArrayLike, raw: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> FloatArray:
        y_arr = _as_1d(y)
        return y_arr[:, None] - _as_raw(raw, y_arr.size, 1)

    def hessian(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        _as_raw(raw, y_arr.size, 1)
        return np.ones((y_arr.size, 1), dtype=np.float64)

    def init_raw_prediction(  # noqa: D102
        self, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> FloatArray:
        y_arr = _as_1d(y)
        w = _as_weights(sample_weight, y_arr.size)
        return np.array([_weighted_mean(y_arr, w)])

    def line_search(  # noqa: D102
        self,
        y: ArrayLike,
        raw: ArrayLike,
        direction: ArrayLike,
        sample_weight: ArrayLike | None = None,
    ) -> FloatArray:
        y_arr, raw_arr, d, w = self._line_search_inputs(y, raw, direction, sample_weight)
        r = y_arr - raw_arr[:, 0]
        dk = d[:, 0]
        denom = float(np.dot(w, dk * dk))
        if denom == 0.0:
            return np.zeros(1)
        step = float(np.dot(w, dk * r)) / denom
        return np.array([_guard_step(self, y_arr, raw_arr, d, w, step)])


class AbsoluteError(BaseLoss):
    """Absolute error ``|y - raw|``.

    The negative gradient is ``sign(y - raw)`` (0 at a tie), the initial prediction is the
    weighted median (inverted-CDF rule, i.e. the lower weighted median, which minimises the
    weighted absolute error), and :meth:`line_search` is exact: the optimal step along ``d`` is
    the weighted median of ``r_i / d_i`` with weights ``w_i |d_i|`` over the samples with
    ``d_i != 0``.

    Examples
    --------
    >>> import numpy as np
    >>> from qascade.losses import AbsoluteError
    >>> AbsoluteError().init_raw_prediction(np.array([0.0, 1.0, 10.0]))
    array([1.])
    """

    name = "absolute_error"

    def per_sample_loss(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        return np.abs(y_arr - _as_raw(raw, y_arr.size, 1)[:, 0])

    def gradient(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        return np.sign(_as_raw(raw, y_arr.size, 1) - y_arr[:, None])

    def init_raw_prediction(  # noqa: D102
        self, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> FloatArray:
        y_arr = _as_1d(y)
        w = _as_weights(sample_weight, y_arr.size)
        return np.array([_weighted_quantile(y_arr, w, 0.5)])

    def line_search(  # noqa: D102
        self,
        y: ArrayLike,
        raw: ArrayLike,
        direction: ArrayLike,
        sample_weight: ArrayLike | None = None,
    ) -> FloatArray:
        y_arr, raw_arr, d, w = self._line_search_inputs(y, raw, direction, sample_weight)
        dk = d[:, 0]
        ww = w * np.abs(dk)
        mask = ww > 0
        if not np.any(mask):
            return np.zeros(1)
        ratio = (y_arr[mask] - raw_arr[mask, 0]) / dk[mask]
        step = _weighted_quantile(ratio, ww[mask], 0.5)
        return np.array([_guard_step(self, y_arr, raw_arr, d, w, step)])


class QuantileLoss(BaseLoss):
    """Pinball (quantile) loss for the ``alpha``-quantile of ``y``.

    The per-sample loss is ``alpha * (y - raw)`` for ``y >= raw`` and
    ``(1 - alpha) * (raw - y)`` otherwise; ``alpha = 0.5`` is half the absolute error. The
    negative gradient is ``alpha`` where ``y > raw``, ``alpha - 1`` where ``y < raw`` and 0 at a
    tie, the initial prediction is the weighted ``alpha``-quantile of ``y`` (inverted-CDF rule),
    and :meth:`line_search` is exact. Along a direction ``d`` the loss is piecewise linear and
    convex in the step ``t``; a sample with ``d_i > 0`` contributes ``|d_i|`` times the pinball
    loss at level ``alpha`` of ``r_i / d_i - t``, one with ``d_i < 0`` the same at level
    ``1 - alpha``, so the minimiser is a weighted quantile of ``r_i / d_i`` with weights
    ``w_i |d_i|`` and sample-dependent levels. It is found by sorting, without iteration.

    Parameters
    ----------
    alpha : float in (0, 1), default=0.9
        Quantile level. The string ``loss="quantile"`` of the regressor uses the default,
        like scikit-learn; pass ``QuantileLoss(alpha=...)`` for other levels.

    Examples
    --------
    >>> import numpy as np
    >>> from qascade.losses import QuantileLoss
    >>> QuantileLoss(alpha=0.5).init_raw_prediction(np.array([0.0, 1.0, 10.0]))
    array([1.])
    """

    name = "quantile"

    def __init__(self, alpha: float = 0.9) -> None:
        if not (isinstance(alpha, int | float) and 0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be a float in (0, 1); got {alpha!r}.")
        self.alpha = float(alpha)

    def __repr__(self) -> str:
        return f"QuantileLoss(alpha={self.alpha!r})"

    def per_sample_loss(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        r = y_arr - _as_raw(raw, y_arr.size, 1)[:, 0]
        return np.where(r >= 0, self.alpha * r, (self.alpha - 1.0) * r)

    def gradient(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        r = y_arr[:, None] - _as_raw(raw, y_arr.size, 1)
        return np.where(r > 0, -self.alpha, np.where(r < 0, 1.0 - self.alpha, 0.0))

    def init_raw_prediction(  # noqa: D102
        self, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> FloatArray:
        y_arr = _as_1d(y)
        w = _as_weights(sample_weight, y_arr.size)
        return np.array([_weighted_quantile(y_arr, w, self.alpha)])

    def line_search(  # noqa: D102
        self,
        y: ArrayLike,
        raw: ArrayLike,
        direction: ArrayLike,
        sample_weight: ArrayLike | None = None,
    ) -> FloatArray:
        y_arr, raw_arr, d, w = self._line_search_inputs(y, raw, direction, sample_weight)
        dk = d[:, 0]
        ww = w * np.abs(dk)
        mask = ww > 0
        if not np.any(mask):
            return np.zeros(1)
        ratio = (y_arr[mask] - raw_arr[mask, 0]) / dk[mask]
        level = np.where(dk[mask] > 0, self.alpha, 1.0 - self.alpha)
        wm = ww[mask]
        order = np.argsort(ratio, kind="stable")
        cum = np.cumsum(wm[order])
        # The slope of the loss in t is -sum(level * w) before the smallest ratio and grows by
        # the weight at every ratio passed; the minimiser is the first ratio with slope >= 0.
        idx = int(np.searchsorted(cum, float(np.dot(level, wm)), side="left"))
        step = float(ratio[order][min(idx, ratio.size - 1)])
        return np.array([_guard_step(self, y_arr, raw_arr, d, w, step)])


class PoissonLoss(BaseLoss):
    """Half Poisson deviance with a log link, for non-negative counts or rates.

    The raw score is ``F = log(mu)`` and the prediction is ``mu = exp(F)`` (see
    :meth:`inverse_link`). The per-sample loss is the half Poisson deviance
    ``y * log(y / mu) - y + mu`` (with ``0 * log 0 = 0``), as in scikit-learn's
    ``HistGradientBoostingRegressor(loss="poisson")``; the negative gradient is ``y - mu``, the
    hessian ``mu`` and the initial raw prediction is ``log`` of the weighted mean of ``y``.
    :meth:`line_search` is the generic safeguarded Newton search.

    ``y`` must be finite and non-negative, and the weighted sum of ``y`` must be positive for
    :meth:`init_raw_prediction`; otherwise a ``ValueError`` is raised.

    Examples
    --------
    >>> import numpy as np
    >>> from qascade.losses import PoissonLoss
    >>> loss = PoissonLoss()
    >>> float(np.exp(loss.init_raw_prediction(np.array([1.0, 2.0, 3.0]))[0]))
    2.0
    """

    name = "poisson"

    @staticmethod
    def _check_y(y: FloatArray) -> None:
        if not np.all(np.isfinite(y)) or np.any(y < 0):
            raise ValueError("PoissonLoss needs finite, non-negative y.")

    def inverse_link(self, raw: ArrayLike) -> FloatArray:  # noqa: D102
        with np.errstate(over="ignore"):
            return np.asarray(np.exp(np.asarray(raw, dtype=np.float64)))

    def per_sample_loss(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        self._check_y(y_arr)
        f = _as_raw(raw, y_arr.size, 1)[:, 0]
        with np.errstate(over="ignore"):
            return np.asarray(xlogy(y_arr, y_arr) - y_arr * f - y_arr + np.exp(f))

    def gradient(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        self._check_y(y_arr)
        with np.errstate(over="ignore"):
            return np.asarray(np.exp(_as_raw(raw, y_arr.size, 1)) - y_arr[:, None])

    def hessian(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        with np.errstate(over="ignore"):
            return np.asarray(np.exp(_as_raw(raw, y_arr.size, 1)))

    def init_raw_prediction(  # noqa: D102
        self, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> FloatArray:
        y_arr = _as_1d(y)
        self._check_y(y_arr)
        w = _as_weights(sample_weight, y_arr.size)
        mean = _weighted_mean(y_arr, w)
        if not mean > 0:
            raise ValueError("PoissonLoss needs a positive (weighted) sum of y.")
        return np.array([math.log(mean)])


class HuberLoss(BaseLoss):
    """Huber loss with a threshold recomputed from the residuals, as in scikit-learn.

    The per-sample loss is ``r**2 / 2`` for ``|r| <= delta`` and
    ``delta * (|r| - delta / 2)`` otherwise, with ``r = y - raw``.

    Parameters
    ----------
    alpha : float, default=0.9
        Quantile of the absolute residuals that defines ``delta`` when ``delta`` is ``None``
        (scikit-learn's ``alpha`` of ``GradientBoostingRegressor(loss="huber")``).
    delta : float or None, default=None
        Fixed threshold. ``None`` (default) recomputes it adaptively; a classical fixed choice
        for residuals of unit scale is ``1.35``.

    Attributes
    ----------
    delta_ : float or None
        The threshold currently in use.

    Notes
    -----
    How ``delta_`` is kept consistent: with ``delta=None``, every call of
    :meth:`negative_gradient` first sets ``delta_`` to the weighted ``alpha``-quantile
    (inverted-CDF rule) of ``|y - raw|`` at the raw predictions it receives, exactly like
    scikit-learn's ``set_huber_delta`` at the start of each stage. :meth:`per_sample_loss`,
    :meth:`loss`, :meth:`gradient`, :meth:`hessian` and :meth:`line_search` never change
    ``delta_``: they use the value set by the last :meth:`negative_gradient` call, so the
    residuals a weak learner is fitted to, the line search and the reported loss of a stage
    all refer to the same Huber function. If ``delta_`` has never been set, the first call of
    any method sets it from its own arguments. :meth:`init_raw_prediction` sets ``delta_``
    from the residuals about the weighted median and returns the constant that minimises the
    Huber loss with that threshold.

    Examples
    --------
    >>> import numpy as np
    >>> from qascade.losses import HuberLoss
    >>> loss = HuberLoss(delta=1.0)
    >>> loss.per_sample_loss(np.array([0.0, 0.0]), np.array([[0.5], [3.0]]))
    array([0.125, 2.5  ])
    """

    name = "huber"

    def __init__(self, alpha: float = 0.9, delta: float | None = None) -> None:
        if not (isinstance(alpha, int | float) and 0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be a float in (0, 1); got {alpha!r}.")
        if delta is not None and not (
            isinstance(delta, int | float) and math.isfinite(delta) and delta > 0
        ):
            raise ValueError(f"delta must be None or a positive finite float; got {delta!r}.")
        self.alpha = float(alpha)
        self.delta = None if delta is None else float(delta)
        self.delta_: float | None = self.delta

    def __repr__(self) -> str:
        return f"HuberLoss(alpha={self.alpha!r}, delta={self.delta!r})"

    def update_delta(
        self, y: ArrayLike, raw: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> float:
        """Recompute ``delta_`` from the residuals (no-op for a fixed ``delta``).

        Parameters
        ----------
        y : array-like of shape (n_samples,)
            Targets.
        raw : array-like of shape (n_samples, 1)
            Raw predictions.
        sample_weight : array-like of shape (n_samples,), default=None
            Non-negative weights.

        Returns
        -------
        float
            The new ``delta_``.

        Examples
        --------
        >>> import numpy as np
        >>> from qascade.losses import SquaredError
        >>> y, raw = np.array([1.0, 2.0, 3.0]), np.array([[0.0], [2.0], [3.0]])
        >>> from qascade.losses import HuberLoss
        >>> HuberLoss(delta=0.5).update_delta(y, raw)
        0.5
        >>> HuberLoss().update_delta(y, raw) > 0
        True
        """
        if self.delta is not None:
            self.delta_ = self.delta
            return self.delta
        y_arr = _as_1d(y)
        w = _as_weights(sample_weight, y_arr.size)
        abs_r = np.abs(y_arr - _as_raw(raw, y_arr.size, 1)[:, 0])
        self.delta_ = _weighted_quantile(abs_r, w, self.alpha)
        return self.delta_

    def _delta(self, y: FloatArray, raw: ArrayLike) -> float:
        if self.delta_ is None:
            return self.update_delta(y, raw)
        return self.delta_

    def per_sample_loss(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        raw_arr = _as_raw(raw, y_arr.size, 1)
        delta = self._delta(y_arr, raw_arr)
        abs_r = np.abs(y_arr - raw_arr[:, 0])
        return np.where(abs_r <= delta, 0.5 * abs_r * abs_r, delta * (abs_r - 0.5 * delta))

    def gradient(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        raw_arr = _as_raw(raw, y_arr.size, 1)
        delta = self._delta(y_arr, raw_arr)
        return np.clip(raw_arr - y_arr[:, None], -delta, delta)

    def negative_gradient(  # noqa: D102
        self, y: ArrayLike, raw: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> FloatArray:
        self.update_delta(y, raw, sample_weight)
        return -self.gradient(y, raw)

    def hessian(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        raw_arr = _as_raw(raw, y_arr.size, 1)
        delta = self._delta(y_arr, raw_arr)
        return (np.abs(y_arr[:, None] - raw_arr) <= delta).astype(np.float64)

    def init_raw_prediction(  # noqa: D102
        self, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> FloatArray:
        y_arr = _as_1d(y)
        w = _as_weights(sample_weight, y_arr.size)
        median = _weighted_quantile(y_arr, w, 0.5)
        start = np.full((y_arr.size, 1), median)
        self.update_delta(y_arr, start, w)
        step = self.line_search(y_arr, start, np.ones((y_arr.size, 1)), w)
        return np.array([median + float(step[0])])


# --------------------------------------------------------------------------------------------
# Classification losses
# --------------------------------------------------------------------------------------------


def _check_binary(y: FloatArray) -> None:
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("LogLoss expects y to contain only the class indices 0 and 1.")


class LogLoss(BaseLoss):
    """Binary logistic loss on log-odds, ``log(1 + exp(raw)) - y * raw`` with ``y`` in {0, 1}.

    The negative gradient is ``y - expit(raw)``; the initial prediction is the log-odds of the
    weighted positive rate (clipped to ``[eps, 1 - eps]``). Computations use ``logaddexp`` and
    ``expit`` and are stable for any finite raw value.

    Attributes
    ----------
    max_step : float
        ``100.0``: one line-search step never changes a log-odds by more than 100 (on separable
        data the exact minimiser is at infinity).

    Examples
    --------
    >>> import numpy as np
    >>> from qascade.losses import LogLoss
    >>> loss = LogLoss()
    >>> raw = loss.init_raw_prediction(np.array([0, 1, 1, 1]))
    >>> np.round(loss.predict_proba(raw.reshape(1, 1)), 3)
    array([[0.25, 0.75]])
    """

    is_classification = True
    name = "log_loss"
    max_step = 100.0

    def per_sample_loss(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        f = _as_raw(raw, y_arr.size, 1)[:, 0]
        return np.asarray(np.logaddexp(0.0, f) - y_arr * f, dtype=np.float64)

    def gradient(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        f = _as_raw(raw, y_arr.size, 1)
        return np.asarray(expit(f) - y_arr[:, None], dtype=np.float64)

    def hessian(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        y_arr = _as_1d(y)
        f = _as_raw(raw, y_arr.size, 1)
        return np.asarray(expit(f) * expit(-f), dtype=np.float64)

    def init_raw_prediction(  # noqa: D102
        self, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> FloatArray:
        y_arr = _as_1d(y)
        _check_binary(y_arr)
        w = _as_weights(sample_weight, y_arr.size)
        p = min(max(_weighted_mean(y_arr, w), _PROBA_EPS), 1.0 - _PROBA_EPS)
        return np.array([math.log(p) - math.log1p(-p)])

    def predict_proba(self, raw: ArrayLike) -> FloatArray:  # noqa: D102
        f = np.asarray(raw, dtype=np.float64).reshape(-1)
        return np.column_stack([expit(-f), expit(f)]).astype(np.float64)

    def predict_log_proba(self, raw: ArrayLike) -> FloatArray:  # noqa: D102
        f = np.asarray(raw, dtype=np.float64).reshape(-1)
        return np.column_stack([-np.logaddexp(0.0, f), -np.logaddexp(0.0, -f)])


class MultinomialLoss(BaseLoss):
    """Multinomial (softmax cross-entropy) loss ``logsumexp(raw) - raw[y]``.

    ``y`` holds integer class indices ``0 .. n_classes - 1``. The negative gradient of column
    ``k`` is ``1[y = k] - softmax(raw)_k``; the initial prediction is the vector of log-priors
    (weighted class frequencies clipped below at ``eps``).

    :meth:`line_search` is the generic one: one cyclic coordinate-descent sweep, i.e. a 1-D
    minimisation of class ``k``'s step while the other columns are held at their current value
    (including the steps already chosen for classes ``< k``). The joint step therefore never
    increases the loss, but it is not the joint minimiser over all ``K`` steps.

    Parameters
    ----------
    n_classes : int or None, default=None
        Number of classes. ``None`` lets :meth:`init_raw_prediction` infer it as
        ``max(y) + 1``.

    Attributes
    ----------
    n_outputs : int
        Equal to ``n_classes`` once known.
    max_step : float
        ``100.0``, as for :class:`LogLoss`.

    Examples
    --------
    >>> import numpy as np
    >>> from qascade.losses import MultinomialLoss
    >>> loss = MultinomialLoss(n_classes=3)
    >>> raw = loss.init_raw_prediction(np.array([0, 1, 1, 2]))
    >>> loss.predict_proba(raw.reshape(1, 3)).round(2)
    array([[0.25, 0.5 , 0.25]])
    """

    is_classification = True
    name = "log_loss"
    max_step = 100.0

    def __init__(self, n_classes: int | None = None) -> None:
        self.n_classes: int | None = None
        if n_classes is not None:
            self.set_n_classes(n_classes)

    def __repr__(self) -> str:
        return f"MultinomialLoss(n_classes={self.n_classes!r})"

    def set_n_classes(self, n_classes: int) -> None:
        """Set the number of classes (and ``n_outputs``).

        Parameters
        ----------
        n_classes : int
            At least 2.

        Examples
        --------
        >>> from qascade.losses import MultinomialLoss
        >>> loss = MultinomialLoss()
        >>> loss.set_n_classes(3)
        >>> loss.n_outputs
        3
        """
        if isinstance(n_classes, bool) or not isinstance(n_classes, int | np.integer):
            raise TypeError(f"n_classes must be an int; got {n_classes!r}.")
        if n_classes < 2:
            raise ValueError(f"n_classes must be at least 2; got {n_classes}.")
        self.n_classes = int(n_classes)
        self.n_outputs = int(n_classes)

    def _labels(self, y: ArrayLike) -> NDArray[np.intp]:
        y_arr = _as_1d(y)
        if self.n_classes is None:
            raise ValueError(
                "MultinomialLoss.n_classes is not set; pass n_classes=... or call "
                "init_raw_prediction first."
            )
        labels = y_arr.astype(np.intp)
        if (
            not np.array_equal(labels, y_arr)
            or np.any(labels < 0)
            or np.any(labels >= self.n_classes)
        ):
            raise ValueError(
                f"MultinomialLoss expects y to contain integer class indices in "
                f"[0, {self.n_classes - 1}]."
            )
        return labels

    def per_sample_loss(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        labels = self._labels(y)
        f = _as_raw(raw, labels.size, self.n_outputs)
        rows = np.arange(labels.size)
        # log(1 + sum_{k != y} exp(f_k - f_y)), written so that a large margin does not cancel
        # to exactly 0 (logsumexp(f) - f_y rounds to 0 for margins above about 37).
        margins = f - f[rows, labels][:, None]
        margins[rows, labels] = -np.inf
        others = np.asarray(logsumexp(margins, axis=1), dtype=np.float64)
        return np.asarray(np.logaddexp(0.0, others), dtype=np.float64)

    def gradient(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        labels = self._labels(y)
        f = _as_raw(raw, labels.size, self.n_outputs)
        g = np.asarray(softmax(f, axis=1), dtype=np.float64)
        g[np.arange(labels.size), labels] -= 1.0
        return g

    def hessian(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        labels = self._labels(y)
        p = np.asarray(softmax(_as_raw(raw, labels.size, self.n_outputs), axis=1))
        return np.asarray(p * (1.0 - p), dtype=np.float64)

    def init_raw_prediction(  # noqa: D102
        self, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> FloatArray:
        y_arr = _as_1d(y)
        if self.n_classes is None:
            if y_arr.size == 0 or np.any(y_arr < 0):
                raise ValueError("Cannot infer n_classes from y; pass n_classes=... .")
            self.set_n_classes(max(int(np.max(y_arr)) + 1, 2))
        labels = self._labels(y_arr)
        w = _as_weights(sample_weight, labels.size)
        assert self.n_classes is not None
        priors = np.bincount(labels, weights=w, minlength=self.n_classes) / w.sum()
        return np.asarray(np.log(np.clip(priors, _PROBA_EPS, 1.0)), dtype=np.float64)

    def predict_proba(self, raw: ArrayLike) -> FloatArray:  # noqa: D102
        f = np.asarray(raw, dtype=np.float64)
        return np.asarray(softmax(f, axis=1), dtype=np.float64)

    def predict_log_proba(self, raw: ArrayLike) -> FloatArray:  # noqa: D102
        f = np.asarray(raw, dtype=np.float64)
        return np.asarray(log_softmax(f, axis=1), dtype=np.float64)


# --------------------------------------------------------------------------------------------
# User-defined loss
# --------------------------------------------------------------------------------------------


class CustomLoss(BaseLoss):
    """Regression loss defined by user callables.

    Parameters
    ----------
    loss_fn : callable
        ``loss_fn(y, raw) -> per-sample losses``, with ``y`` and ``raw`` of shape
        ``(n_samples,)``; must return a finite array of shape ``(n_samples,)``.
    gradient_fn : callable
        ``gradient_fn(y, raw) -> dLoss/draw`` of shape ``(n_samples,)`` (the derivative, not the
        negative derivative).
    init_fn : callable or None, default=None
        ``init_fn(y, sample_weight) -> float``: the constant initial raw prediction;
        ``sample_weight`` is always an array. ``None`` starts from the weighted mean of ``y``
        and runs :meth:`line_search` along the constant direction, which gives the minimising
        constant for convex losses.
    name : str, default="custom"
        Name used in messages and ``repr``.

    Notes
    -----
    A model that holds a ``CustomLoss`` can be pickled only if the callables can (module-level
    functions, not lambdas).

    Examples
    --------
    >>> import numpy as np
    >>> from qascade.losses import CustomLoss
    >>> quartic = CustomLoss(lambda y, f: (y - f) ** 4, lambda y, f: -4 * (y - f) ** 3,
    ...                      name="quartic")
    >>> float(quartic.init_raw_prediction(np.array([0.0, 2.0]))[0])
    1.0
    """

    def __init__(
        self,
        loss_fn: Callable[[FloatArray, FloatArray], ArrayLike],
        gradient_fn: Callable[[FloatArray, FloatArray], ArrayLike],
        init_fn: Callable[[FloatArray, FloatArray], Any] | None = None,
        name: str = "custom",
    ) -> None:
        for arg, label in ((loss_fn, "loss_fn"), (gradient_fn, "gradient_fn")):
            if not callable(arg):
                raise TypeError(f"{label} must be callable; got {arg!r}.")
        if init_fn is not None and not callable(init_fn):
            raise TypeError(f"init_fn must be callable or None; got {init_fn!r}.")
        if not isinstance(name, str):
            raise TypeError(f"name must be a str; got {name!r}.")
        self.loss_fn = loss_fn
        self.gradient_fn = gradient_fn
        self.init_fn = init_fn
        self.name = name

    def __repr__(self) -> str:
        return f"CustomLoss(name={self.name!r})"

    def _call(
        self,
        fn: Callable[[FloatArray, FloatArray], ArrayLike],
        label: str,
        y: ArrayLike,
        raw: ArrayLike,
    ) -> FloatArray:
        y_arr = _as_1d(y)
        f = _as_raw(raw, y_arr.size, 1)[:, 0].copy()
        result = fn(y_arr.copy(), f)
        try:
            out = np.asarray(result, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{label} of loss {self.name!r} must return a numeric array; got {result!r}."
            ) from exc
        if out.shape != (y_arr.size,):
            raise ValueError(
                f"{label} of loss {self.name!r} must return an array of shape "
                f"({y_arr.size},) (one value per sample) for y and raw of shape "
                f"({y_arr.size},); got shape {out.shape}."
            )
        if not np.all(np.isfinite(out)):
            raise ValueError(f"{label} of loss {self.name!r} returned NaN or infinity.")
        return out

    def per_sample_loss(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        return self._call(self.loss_fn, "loss_fn", y, raw)

    def gradient(self, y: ArrayLike, raw: ArrayLike) -> FloatArray:  # noqa: D102
        return self._call(self.gradient_fn, "gradient_fn", y, raw).reshape(-1, 1)

    def init_raw_prediction(  # noqa: D102
        self, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> FloatArray:
        y_arr = _as_1d(y)
        w = _as_weights(sample_weight, y_arr.size)
        if self.init_fn is not None:
            value = np.asarray(self.init_fn(y_arr.copy(), w.copy()), dtype=np.float64)
            if value.size != 1 or not np.all(np.isfinite(value)):
                raise ValueError(
                    f"init_fn of loss {self.name!r} must return one finite number; got {value!r}."
                )
            return value.reshape(1)
        start = np.full((y_arr.size, 1), _weighted_mean(y_arr, w))
        step = self.line_search(y_arr, start, np.ones((y_arr.size, 1)), w)
        return np.array([start[0, 0] + float(step[0])])


# --------------------------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------------------------

_REGRESSION_LOSSES: dict[str, type[BaseLoss]] = {
    "squared_error": SquaredError,
    "absolute_error": AbsoluteError,
    "huber": HuberLoss,
    "quantile": QuantileLoss,
    "poisson": PoissonLoss,
}
_CLASSIFICATION_LOSSES = ("log_loss",)


def get_loss(
    name_or_instance: str | BaseLoss,
    *,
    classification: bool,
    n_classes: int | None = None,
) -> BaseLoss:
    """Resolve a loss name or instance into a fresh :class:`BaseLoss`.

    Parameters
    ----------
    name_or_instance : str or BaseLoss
        ``"squared_error"``, ``"absolute_error"``, ``"huber"``, ``"quantile"`` (``alpha=0.9``),
        ``"poisson"`` (regression) or ``"log_loss"``
        (classification), or a loss instance. An instance is deep-copied, so fitting never
        mutates the caller's object.
    classification : bool
        Whether the loss is for a classifier.
    n_classes : int or None, default=None
        Number of classes (classification only). ``"log_loss"`` gives :class:`LogLoss` for
        ``None`` or 2 classes and :class:`MultinomialLoss` for more.

    Returns
    -------
    BaseLoss

    Raises
    ------
    ValueError
        For an unknown name, or a regression loss used for classification (or vice versa).
    TypeError
        If ``name_or_instance`` is neither a string nor a :class:`BaseLoss`.

    Examples
    --------
    >>> from qascade.losses import get_loss
    >>> get_loss("log_loss", classification=True, n_classes=3)
    MultinomialLoss(n_classes=3)
    """
    kind = "classification" if classification else "regression"
    if isinstance(name_or_instance, BaseLoss):
        loss = copy.deepcopy(name_or_instance)
        if loss.is_classification != classification:
            other = "classification" if loss.is_classification else "regression"
            raise ValueError(
                f"{loss!r} is a {other} loss and cannot be used for {kind}. "
                f"Use a {kind} loss (e.g. "
                f"{'log_loss' if classification else 'squared_error'!r})."
            )
        if classification and n_classes is not None:
            if isinstance(loss, MultinomialLoss):
                loss.set_n_classes(n_classes)
            elif loss.n_outputs == 1 and n_classes > 2:
                raise ValueError(
                    f"{loss!r} is a binary loss but y has {n_classes} classes. Use "
                    "loss='log_loss' (multinomial for more than two classes) or a "
                    "MultinomialLoss."
                )
        return loss
    if not isinstance(name_or_instance, str):
        raise TypeError(
            f"loss must be a string or a qascade.losses.BaseLoss instance; got "
            f"{name_or_instance!r}."
        )
    name = name_or_instance
    if classification:
        if name in _CLASSIFICATION_LOSSES:
            if n_classes is None or n_classes <= 2:
                return LogLoss()
            return MultinomialLoss(n_classes)
        if name in _REGRESSION_LOSSES:
            raise ValueError(
                f"loss={name!r} is a regression loss; a classifier supports "
                f"{list(_CLASSIFICATION_LOSSES)} or a classification BaseLoss instance."
            )
    else:
        if name in _REGRESSION_LOSSES:
            return _REGRESSION_LOSSES[name]()
        if name in _CLASSIFICATION_LOSSES:
            raise ValueError(
                f"loss={name!r} is a classification loss; use QNNBoostClassifier, or one of "
                f"{sorted(_REGRESSION_LOSSES)} for regression."
            )
    valid = list(_CLASSIFICATION_LOSSES) if classification else sorted(_REGRESSION_LOSSES)
    raise ValueError(f"Unknown {kind} loss {name!r}; valid names are {valid}.")
