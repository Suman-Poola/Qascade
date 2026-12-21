"""Optimisers for circuit weights: Adam, SPSA, a sequential minimiser and a SciPy wrapper.

All optimisers share one interface, :meth:`BaseOptimizer.minimize`, and follow scikit-learn
parameter conventions (no logic in ``__init__``, ``get_params``/``set_params``), so they can be
cloned with :func:`sklearn.base.clone` and pickled. Parameters are validated when
:meth:`~BaseOptimizer.minimize` is called (and by :func:`get_optimizer`).

Conventions shared by every optimiser
-------------------------------------
* ``fun(x) -> float`` and ``value_and_gradient(x) -> (float, gradient)`` may be stochastic
  (for example evaluated on a mini-batch drawn inside the closure). They receive a copy of the
  iterate, so they may keep or modify it.
* ``rng`` is a :class:`numpy.random.Generator`, an integer seed, or ``None`` (a fresh default
  generator). Global NumPy random state is never used. Given the same seed and a deterministic
  objective, results are identical.
* ``callback(iteration, x, value)`` is called once per iteration with the 1-based iteration
  number, a copy of the iterate and the objective value attributed to it; returning ``True``
  stops the run (``converged`` is then False).
* ``n_function_evaluations`` counts calls of ``fun`` and ``n_gradient_evaluations`` counts calls
  of ``value_and_gradient`` (each of which also returns a value); both are counted by the base
  class around the user's callables, so they are exact.
* An empty ``x0`` returns immediately after a single call of ``fun``.
* A non-finite objective value or gradient raises ``ValueError``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any, ClassVar, Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize as _scipy_optimize
from sklearn.base import BaseEstimator, clone

__all__ = [
    "SPSA",
    "Adam",
    "BaseOptimizer",
    "OptimizerResult",
    "ScipyOptimizer",
    "SequentialMinimizer",
    "get_optimizer",
]

FloatArray = NDArray[np.float64]
# Method names and options are validated here at run time; scipy-stubs' overloads of
# ``minimize`` require literal method names, so the call goes through a plain callable.
_scipy_minimize: Callable[..., Any] = _scipy_optimize.minimize
Objective = Callable[[FloatArray], float]
ValueAndGradient = Callable[[FloatArray], tuple[float, ArrayLike]]
Callback = Callable[[int, FloatArray, float], "bool | None"]


@dataclass
class OptimizerResult:
    """Outcome of :meth:`BaseOptimizer.minimize`.

    Attributes
    ----------
    x : ndarray of shape (n,)
        Returned iterate (the best one found, see each optimiser for the exact policy).
    fun : float
        Objective value recorded for ``x``.
    n_iter : int
        Number of iterations performed.
    n_function_evaluations : int
        Number of calls of ``fun``.
    n_gradient_evaluations : int
        Number of calls of ``value_and_gradient``.
    converged : bool
        True when a convergence criterion was met; False when the run stopped because of
        ``max_iter`` or the callback.
    history : list of float
        Objective value per iteration (length ``n_iter``).
    message : str
        Human-readable reason for termination.

    Examples
    --------
    >>> import numpy as np
    >>> r = OptimizerResult(np.zeros(2), 0.0, 1, 2, 0, True, [0.0], "done")
    >>> r.n_function_evaluations
    2
    """

    x: FloatArray
    fun: float
    n_iter: int
    n_function_evaluations: int
    n_gradient_evaluations: int
    converged: bool
    history: list[float] = field(default_factory=list)
    message: str = ""


class _Outcome(NamedTuple):
    x: FloatArray
    fun: float
    n_iter: int
    converged: bool
    history: list[float]
    message: str


# --------------------------------------------------------------------------------------------
# validation helpers
# --------------------------------------------------------------------------------------------


def _real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__} {value!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result}.")
    return result


def _positive(value: object, name: str) -> float:
    result = _real(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {result}.")
    return result


def _non_negative(value: object, name: str) -> float:
    result = _real(value, name)
    if result < 0:
        raise ValueError(f"{name} must be non-negative, got {result}.")
    return result


def _unit_interval(value: object, name: str) -> float:
    result = _real(value, name)
    if not 0 <= result < 1:
        raise ValueError(f"{name} must be in [0, 1), got {result}.")
    return result


def _integer(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__} {value!r}.")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {result}.")
    return result


def _check_x0(x0: ArrayLike) -> FloatArray:
    x = np.array(x0, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"x0 must be one-dimensional, got shape {x.shape}.")
    if not np.all(np.isfinite(x)):
        raise ValueError("x0 contains non-finite values.")
    return x


def _check_rng(rng: object) -> np.random.Generator:
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, np.random.Generator):
        return rng
    if not isinstance(rng, bool) and isinstance(rng, Integral):
        return np.random.default_rng(int(rng))
    raise TypeError(
        f"rng must be a numpy.random.Generator, an int seed or None, got {type(rng).__name__}."
    )


def _as_value(raw: object, source: str) -> float:
    array = np.asarray(raw, dtype=np.float64)
    if array.size != 1:
        raise ValueError(f"{source} must return a scalar, got an array of shape {array.shape}.")
    value = float(array.reshape(()))
    if not math.isfinite(value):
        raise ValueError(
            f"{source} returned a non-finite value ({value}); check the objective, or use a "
            "smaller learning rate."
        )
    return value


def _rademacher(rng: np.random.Generator, size: int) -> FloatArray:
    return 2.0 * rng.integers(0, 2, size=size).astype(np.float64) - 1.0


def _missing_gradient_message(name: str) -> str:
    return (
        f"{name} needs gradients, but value_and_gradient was not given. Pass "
        "value_and_gradient=..., or use a gradient-free optimizer such as optimizer='spsa' or "
        "optimizer='cobyla'."
    )


class _CountedObjective:
    """Wrap the user's callables, count calls and check their outputs."""

    def __init__(
        self, fun: Objective, value_and_gradient: ValueAndGradient | None, size: int
    ) -> None:
        self._fun = fun
        self._value_and_gradient = value_and_gradient
        self._size = size
        self.n_function_evaluations = 0
        self.n_gradient_evaluations = 0

    @property
    def has_gradient(self) -> bool:
        return self._value_and_gradient is not None

    def value(self, x: FloatArray) -> float:
        self.n_function_evaluations += 1
        return _as_value(self._fun(np.array(x, dtype=np.float64)), "fun")

    def value_and_gradient(self, x: FloatArray) -> tuple[float, FloatArray]:
        if self._value_and_gradient is None:
            raise ValueError(_missing_gradient_message("This optimizer"))
        self.n_gradient_evaluations += 1
        result = self._value_and_gradient(np.array(x, dtype=np.float64))
        if not isinstance(result, tuple) or len(result) != 2:
            raise TypeError("value_and_gradient must return a tuple (value, gradient).")
        value = _as_value(result[0], "value_and_gradient")
        gradient = np.asarray(result[1], dtype=np.float64)
        if gradient.shape != (self._size,):
            raise ValueError(
                f"value_and_gradient returned a gradient of shape {gradient.shape}; expected "
                f"({self._size},)."
            )
        if not np.all(np.isfinite(gradient)):
            raise ValueError("value_and_gradient returned a non-finite gradient.")
        return value, gradient


def _notify(callback: Callback | None, iteration: int, x: FloatArray, value: float) -> bool:
    if callback is None:
        return False
    return bool(callback(iteration, x.copy(), value))


# --------------------------------------------------------------------------------------------
# base class
# --------------------------------------------------------------------------------------------


class BaseOptimizer(BaseEstimator, ABC):  # type: ignore[misc]
    """Base class of Qascade optimisers.

    Subclasses implement ``_validate_params`` and ``_run``; :meth:`minimize` handles input
    checking, random generators, the empty-``x0`` case and exact evaluation counting.

    Attributes
    ----------
    requires_gradient : bool
        Class attribute: True when :meth:`minimize` needs ``value_and_gradient``.

    Examples
    --------
    >>> import numpy as np
    >>> opt = SPSA(max_iter=50)
    >>> res = opt.minimize(lambda x: float(np.sum(x**2)), np.ones(2), rng=0)
    >>> res.fun < 2.0
    True
    """

    requires_gradient: ClassVar[bool] = False

    @property
    def accepts_gradient(self) -> bool:
        """Whether :meth:`minimize` uses ``value_and_gradient`` when it is given.

        Examples
        --------
        >>> from qascade.optimizers import SPSA, Adam
        >>> Adam().accepts_gradient, SPSA().accepts_gradient
        (True, False)
        """
        return self.requires_gradient

    def minimize(
        self,
        fun: Objective,
        x0: ArrayLike,
        *,
        value_and_gradient: ValueAndGradient | None = None,
        rng: np.random.Generator | int | None = None,
        callback: Callback | None = None,
    ) -> OptimizerResult:
        """Minimise ``fun`` starting from ``x0``.

        Parameters
        ----------
        fun : callable
            ``fun(x) -> float``; may be stochastic.
        x0 : array-like of shape (n,)
            Starting point; ``n`` may be 0.
        value_and_gradient : callable, optional
            ``value_and_gradient(x) -> (float, ndarray of shape (n,))``. Required when
            :attr:`requires_gradient` is True.
        rng : numpy.random.Generator, int or None, optional
            Source of randomness; ``None`` creates a fresh default generator.
        callback : callable, optional
            ``callback(iteration, x, value)``, called once per iteration; returning True stops.

        Returns
        -------
        OptimizerResult
            The result.

        Raises
        ------
        ValueError
            For invalid optimiser parameters, a bad ``x0``, a missing gradient for a
            gradient-based optimiser, or non-finite objective values.
        TypeError
            For arguments of the wrong type.

        Examples
        --------
        >>> import numpy as np
        >>> res = Adam(learning_rate=0.1, max_iter=100).minimize(
        ...     lambda x: float(x @ x), np.ones(2),
        ...     value_and_gradient=lambda x: (float(x @ x), 2 * x))
        >>> bool(np.allclose(res.x, 0, atol=0.05))
        True
        """
        self._validate_params()
        if not callable(fun):
            raise TypeError(f"fun must be callable, got {type(fun).__name__}.")
        if value_and_gradient is not None and not callable(value_and_gradient):
            raise TypeError(
                f"value_and_gradient must be callable or None, got "
                f"{type(value_and_gradient).__name__}."
            )
        if callback is not None and not callable(callback):
            raise TypeError(f"callback must be callable or None, got {type(callback).__name__}.")
        x = _check_x0(x0)
        generator = _check_rng(rng)
        if self.requires_gradient and value_and_gradient is None:
            raise ValueError(_missing_gradient_message(type(self).__name__))
        objective = _CountedObjective(fun, value_and_gradient, x.size)
        if x.size == 0:
            value = objective.value(x)
            outcome = _Outcome(x, value, 0, True, [], "x0 is empty; nothing to optimise.")
        else:
            outcome = self._run(objective, x, generator, callback)
        return OptimizerResult(
            x=outcome.x,
            fun=outcome.fun,
            n_iter=outcome.n_iter,
            n_function_evaluations=objective.n_function_evaluations,
            n_gradient_evaluations=objective.n_gradient_evaluations,
            converged=outcome.converged,
            history=outcome.history,
            message=outcome.message,
        )

    @abstractmethod
    def _validate_params(self) -> None:
        """Raise ``TypeError``/``ValueError`` for invalid parameters."""

    @abstractmethod
    def _run(
        self,
        objective: _CountedObjective,
        x: FloatArray,
        rng: np.random.Generator,
        callback: Callback | None,
    ) -> _Outcome:
        """Run the optimisation on a non-empty ``x``."""


# --------------------------------------------------------------------------------------------
# Adam
# --------------------------------------------------------------------------------------------


class Adam(BaseOptimizer):
    """Adam (Kingma and Ba, 2015) with step schedules, gradient clipping and early stopping.

    Each iteration calls ``value_and_gradient`` once at the current iterate, records the value
    in ``history``, then takes an Adam step. The returned iterate is the one with the lowest
    recorded (possibly noisy) value. If the run ends because ``max_iter`` was reached, the
    final, not yet evaluated iterate is evaluated once with ``fun`` and is returned if it is
    better. Early stopping: when ``n_iter_no_change`` consecutive iterations fail to improve the
    best value by more than ``tol``, the run stops with ``converged=True``.

    Parameters
    ----------
    learning_rate : float, default=0.1
        Step size, positive.
    max_iter : int, default=50
        Maximum number of iterations (gradient evaluations), at least 1.
    beta1, beta2 : float, default=0.9, 0.999
        Exponential decay rates of the moment estimates, in [0, 1).
    epsilon : float, default=1e-8
        Positive constant added to the denominator.
    tol : float, default=0.0
        Minimum improvement of the best value that resets the no-change counter.
    n_iter_no_change : int or None, default=10
        Patience for early stopping; ``None`` disables it.
    schedule : {"cosine", "exponential"}, callable or None, default=None
        Multiplier of ``learning_rate`` at iteration ``t = 0, 1, ...`` (counted from 0, with
        ``max_iter`` iterations in all). ``None`` keeps the step constant. ``"cosine"`` uses
        ``0.5 * (1 + cos(pi * t / max_iter))``, falling from 1 to about 0 over the run.
        ``"exponential"`` uses ``decay ** t``. A callable ``schedule(t, max_iter)`` returns the
        multiplier, which must be finite and non-negative; otherwise ``ValueError`` names the
        iteration.
    clip_norm : float or None, default=None
        Positive. Before the moment updates, a gradient whose Euclidean norm exceeds
        ``clip_norm`` is rescaled to that norm, keeping its direction. ``None`` disables
        clipping.
    decay : float, default=0.95
        Per-iteration factor in (0, 1], used only with ``schedule="exponential"``. It is
        validated whatever the schedule.

    Examples
    --------
    >>> import numpy as np
    >>> vg = lambda x: (float(np.sum((x - 1) ** 2)), 2 * (x - 1))
    >>> res = Adam(max_iter=200).minimize(lambda x: vg(x)[0], np.zeros(3), value_and_gradient=vg)
    >>> bool(np.allclose(res.x, 1, atol=0.05)), res.n_gradient_evaluations <= 200
    (True, True)
    """

    requires_gradient: ClassVar[bool] = True

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_iter: int = 50,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        tol: float = 0.0,
        n_iter_no_change: int | None = 10,
        schedule: Literal["cosine", "exponential"] | Callable[[int, int], float] | None = None,
        clip_norm: float | None = None,
        decay: float = 0.95,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.schedule = schedule
        self.clip_norm = clip_norm
        self.decay = decay

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Instances pickled by 0.1.0rc1 (for example inside a saved learner) lack the schedule
        # parameters; give them the defaults so ``get_params``, ``clone`` and ``minimize`` work.
        state = {"schedule": None, "clip_norm": None, "decay": 0.95, **state}
        super().__setstate__(state)

    def _validate_params(self) -> None:
        _positive(self.learning_rate, "learning_rate")
        _integer(self.max_iter, "max_iter", 1)
        _unit_interval(self.beta1, "beta1")
        _unit_interval(self.beta2, "beta2")
        _positive(self.epsilon, "epsilon")
        _non_negative(self.tol, "tol")
        if self.n_iter_no_change is not None:
            _integer(self.n_iter_no_change, "n_iter_no_change", 1)
        if self.schedule is not None and not callable(self.schedule):
            if not isinstance(self.schedule, str):
                raise TypeError(
                    "schedule must be None, 'cosine', 'exponential' or a callable, got "
                    f"{type(self.schedule).__name__}."
                )
            if self.schedule not in ("cosine", "exponential"):
                raise ValueError(
                    "schedule must be None, 'cosine', 'exponential' or a callable, got "
                    f"{self.schedule!r}."
                )
        if self.clip_norm is not None:
            _positive(self.clip_norm, "clip_norm")
        decay = _real(self.decay, "decay")
        if not 0 < decay <= 1:
            raise ValueError(f"decay must be in (0, 1], got {decay}.")

    def _step_multiplier(self, t: int) -> float | None:
        """Return the schedule's multiplier of the step at iteration ``t`` (None: constant)."""
        schedule = self.schedule
        if schedule is None:
            return None
        if isinstance(schedule, str):
            if schedule == "cosine":
                return 0.5 * (1.0 + math.cos(math.pi * t / int(self.max_iter)))
            return float(self.decay) ** t
        raw = schedule(t, int(self.max_iter))
        try:
            multiplier = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"schedule must return a number; it returned {raw!r} at iteration {t} "
                "(counted from 0)."
            ) from exc
        if not math.isfinite(multiplier) or multiplier < 0:
            raise ValueError(
                "schedule must return a finite, non-negative multiplier; it returned "
                f"{multiplier} at iteration {t} (counted from 0)."
            )
        return multiplier

    def _run(
        self,
        objective: _CountedObjective,
        x: FloatArray,
        rng: np.random.Generator,
        callback: Callback | None,
    ) -> _Outcome:
        lr = float(self.learning_rate)
        beta1, beta2, eps, tol = (
            float(self.beta1),
            float(self.beta2),
            float(self.epsilon),
            float(self.tol),
        )
        patience = self.n_iter_no_change
        clip = None if self.clip_norm is None else float(self.clip_norm)
        m = np.zeros_like(x)
        v = np.zeros_like(x)
        best_x, best_value = x.copy(), math.inf
        history: list[float] = []
        no_change = 0
        converged = False
        message = "Maximum number of iterations reached."
        for k in range(int(self.max_iter)):
            value, gradient = objective.value_and_gradient(x)
            history.append(value)
            no_change = 0 if value < best_value - tol else no_change + 1
            if value < best_value:
                best_x, best_value = x.copy(), value
            if _notify(callback, k + 1, x, value):
                message = "Stopped by the callback."
                break
            if patience is not None and no_change >= patience:
                converged = True
                message = (
                    f"The best value did not improve by more than tol={tol} for "
                    f"{patience} iterations."
                )
                break
            if clip is not None:
                norm = float(np.linalg.norm(gradient))
                if norm > clip:
                    gradient = gradient * (clip / norm)
            m = beta1 * m + (1.0 - beta1) * gradient
            v = beta2 * v + (1.0 - beta2) * gradient * gradient
            m_hat = m / (1.0 - beta1 ** (k + 1))
            v_hat = v / (1.0 - beta2 ** (k + 1))
            multiplier = self._step_multiplier(k)
            step = lr if multiplier is None else lr * multiplier
            x = x - step * m_hat / (np.sqrt(v_hat) + eps)
        else:
            value = objective.value(x)
            if value < best_value:
                best_x, best_value = x.copy(), value
        return _Outcome(best_x, best_value, len(history), converged, history, message)


# --------------------------------------------------------------------------------------------
# SPSA
# --------------------------------------------------------------------------------------------


class SPSA(BaseOptimizer):
    """Simultaneous perturbation stochastic approximation (Spall, 1998).

    Iteration ``k = 0, 1, ...`` draws a Rademacher vector ``delta``, evaluates
    ``y± = fun(x ± c_k delta)`` (two function values) and updates
    ``x <- x - a_k (y+ - y-) / (2 c_k) * delta`` with the gains ``a_k = a / (k + 1 + A)**alpha``
    and ``c_k = c / (k + 1)**gamma``. ``history`` holds ``(y+ + y-) / 2``, an estimate of the
    objective at the current iterate (exact up to ``O(c_k**2)`` for smooth objectives).

    **Calibration.** If ``learning_rate`` (``a``) is None it is calibrated at ``x0`` before the
    first iteration: ``calibration_steps`` random directions give gradient-magnitude estimates
    ``|fun(x0 + c delta) - fun(x0 - c delta)| / (2 c)``; with ``g`` their mean,
    ``a = first_step * (1 + A)**alpha / g``, so that every component of the first update has
    magnitude about ``first_step``. If ``g`` is 0 (flat objective) ``g = 1`` is used. This costs
    ``2 * calibration_steps`` calls of ``fun``, which are included in
    ``n_function_evaluations``.

    **Returned iterate.** The iterate with the lowest estimate ``(y+ + y-) / 2`` is tracked.
    After the loop the last iterate and that best iterate are each evaluated once more with
    ``fun`` (once if they coincide) and the one with the lower fresh value is returned, with
    that value as ``fun``. SPSA has no convergence test, so ``converged`` is always False
    (except for an empty ``x0``).

    Parameters
    ----------
    max_iter : int, default=100
        Number of iterations, at least 1.
    learning_rate : float or None, default=None
        Gain numerator ``a``; ``None`` calibrates it as described above.
    perturbation : float or None, default=None
        Perturbation numerator ``c``; ``None`` means 0.1.
    alpha, gamma : float, default=0.602, 0.101
        Gain-sequence exponents (Spall's recommended values).
    stability_constant : float or None, default=None
        ``A``; ``None`` means ``0.1 * max_iter``.
    first_step : float, default=0.2
        Target size of each component of the first update when calibrating.
    calibration_steps : int, default=5
        Number of gradient-magnitude estimates used for the calibration.

    Examples
    --------
    >>> import numpy as np
    >>> res = SPSA(max_iter=200).minimize(lambda x: float(np.sum((x - 1) ** 2)), np.zeros(2),
    ...                                   rng=0)
    >>> bool(np.allclose(res.x, 1, atol=0.1)), res.n_function_evaluations
    (True, 412)
    """

    requires_gradient: ClassVar[bool] = False

    def __init__(
        self,
        max_iter: int = 100,
        learning_rate: float | None = None,
        perturbation: float | None = None,
        alpha: float = 0.602,
        gamma: float = 0.101,
        stability_constant: float | None = None,
        first_step: float = 0.2,
        calibration_steps: int = 5,
    ) -> None:
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.perturbation = perturbation
        self.alpha = alpha
        self.gamma = gamma
        self.stability_constant = stability_constant
        self.first_step = first_step
        self.calibration_steps = calibration_steps

    def _validate_params(self) -> None:
        _integer(self.max_iter, "max_iter", 1)
        if self.learning_rate is not None:
            _positive(self.learning_rate, "learning_rate")
        if self.perturbation is not None:
            _positive(self.perturbation, "perturbation")
        _positive(self.alpha, "alpha")
        _positive(self.gamma, "gamma")
        if self.stability_constant is not None:
            _non_negative(self.stability_constant, "stability_constant")
        _positive(self.first_step, "first_step")
        _integer(self.calibration_steps, "calibration_steps", 1)

    def _calibrate(
        self,
        objective: _CountedObjective,
        x: FloatArray,
        rng: np.random.Generator,
        c: float,
        stability: float,
    ) -> float:
        steps = int(self.calibration_steps)
        total = 0.0
        for _ in range(steps):
            delta = _rademacher(rng, x.size)
            plus = objective.value(x + c * delta)
            minus = objective.value(x - c * delta)
            total += abs(plus - minus) / (2.0 * c)
        magnitude = total / steps
        if magnitude == 0.0:
            magnitude = 1.0
        gain = math.pow(1.0 + stability, float(self.alpha))
        return float(self.first_step) * gain / magnitude

    def _run(
        self,
        objective: _CountedObjective,
        x: FloatArray,
        rng: np.random.Generator,
        callback: Callback | None,
    ) -> _Outcome:
        max_iter = int(self.max_iter)
        alpha, gamma = float(self.alpha), float(self.gamma)
        c = 0.1 if self.perturbation is None else float(self.perturbation)
        stability = (
            0.1 * max_iter if self.stability_constant is None else float(self.stability_constant)
        )
        if self.learning_rate is None:
            a = self._calibrate(objective, x, rng, c, stability)
        else:
            a = float(self.learning_rate)
        best_x, best_estimate = x.copy(), math.inf
        history: list[float] = []
        message = "Maximum number of iterations reached."
        for k in range(max_iter):
            a_k = a / math.pow(k + 1 + stability, alpha)
            c_k = c / math.pow(k + 1, gamma)
            delta = _rademacher(rng, x.size)
            plus = objective.value(x + c_k * delta)
            minus = objective.value(x - c_k * delta)
            estimate = 0.5 * (plus + minus)
            history.append(estimate)
            if estimate < best_estimate:
                best_x, best_estimate = x.copy(), estimate
            if _notify(callback, k + 1, x, estimate):
                message = "Stopped by the callback."
                break
            x = x - a_k * (plus - minus) / (2.0 * c_k) * delta
        final_x, final_value = x, objective.value(x)
        if not np.array_equal(best_x, x):
            best_value = objective.value(best_x)
            if best_value < final_value:
                final_x, final_value = best_x, best_value
        return _Outcome(final_x.copy(), final_value, len(history), False, history, message)


# --------------------------------------------------------------------------------------------
# sequential minimisation (Rotosolve)
# --------------------------------------------------------------------------------------------

_SEQUENTIAL_ORDERS = ("cyclic", "random")


def _fit_trigonometric(samples: FloatArray) -> tuple[float, FloatArray, FloatArray]:
    """Return ``(a0, a, b)`` of ``f(t) = a0 + sum_k a_k cos(k t) + b_k sin(k t)``.

    ``samples`` holds ``f`` at the ``2K + 1`` equidistant points ``t_m = 2 pi m / (2K + 1)``;
    the discrete Fourier transform recovers the degree-``K`` trigonometric polynomial exactly.
    """
    n = samples.size
    k = (n - 1) // 2
    coefficients = np.fft.fft(samples) / n
    return (
        float(coefficients[0].real),
        2.0 * coefficients[1 : k + 1].real,
        -2.0 * coefficients[1 : k + 1].imag,
    )


def _minimize_trigonometric(samples: FloatArray) -> tuple[float, float]:
    """Return ``(t, f(t))`` for the global minimum of the trigonometric fit of ``samples``.

    The fit is evaluated on a dense periodic grid of ``max(512, 64 (2K+1))`` points, which is
    far finer than the ``pi / K`` spacing of the extrema of a degree-``K`` polynomial; every grid
    local minimum is then refined by bounded Brent search inside its two neighbouring cells and
    the lowest refined value wins. ``t`` is returned in ``(-pi, pi]``.
    """
    a0, a, b = _fit_trigonometric(samples)
    harmonics = np.arange(1, a.size + 1, dtype=np.float64)

    def value(t: float | NDArray[np.floating[Any]]) -> FloatArray:
        phase = np.multiply.outer(np.asarray(t, dtype=np.float64), harmonics)
        return np.asarray(a0 + np.cos(phase) @ a + np.sin(phase) @ b, dtype=np.float64)

    size = max(512, 64 * samples.size)
    step = 2.0 * math.pi / size
    grid = step * np.arange(size)
    values = value(grid)
    is_local = (values <= np.roll(values, 1)) & (values <= np.roll(values, -1))
    lowest = int(np.argmin(values))
    best_t, best_value = float(grid[lowest]), float(values[lowest])
    for index in np.flatnonzero(is_local):
        centre = float(grid[index])
        refined = _scipy_optimize.minimize_scalar(
            lambda t: float(value(t)),
            bounds=(centre - step, centre + step),
            method="bounded",
            options={"xatol": 1e-12},
        )
        if refined.fun < best_value:
            best_t, best_value = float(refined.x), float(refined.fun)
    wrapped = (best_t + math.pi) % (2.0 * math.pi) - math.pi
    return wrapped, best_value


class SequentialMinimizer(BaseOptimizer):
    """Gradient-free coordinate-wise minimisation by trigonometric reconstruction (Rotosolve).

    Each sweep visits every coordinate once; for coordinate ``j`` it evaluates ``fun`` at the
    ``2K + 1`` equidistant angles ``x_j + 2 pi m / (2K + 1)``, ``m = 0, ..., 2K`` (the others
    held fixed), reconstructs the one-parameter function exactly as a trigonometric polynomial
    of degree ``K`` and moves ``x_j`` to its global minimum. With ``K = 1`` this is
    Rotosolve (Ostaszewski et al., 2021; Nakanishi, Fujii and Todo, 2020); larger ``K`` is the
    general reconstruction of Wierichs et al. (2022). There is no learning rate.

    **Cost.** Every full sweep costs exactly ``n * (2K + 1)`` calls of ``fun`` (``n`` is the
    size of ``x0``); the final iterate then costs one more. The current point is one of the
    ``2K + 1`` evaluations of the first coordinate of a sweep, so its value is free and is
    recorded in ``history``: ``history[k]`` is the value at the iterate that starts sweep ``k``
    (as for :class:`Adam`). ``max_iter`` is a number of sweeps. If the run is stopped by the
    callback or by early stopping, the stopping sweep has evaluated its first coordinate but
    not updated it, so that sweep costs ``2K + 1`` calls only.

    **Returned iterate.** The one with the lowest recorded value; if ``max_iter`` is reached
    the final iterate is evaluated once and returned if it is better. A coordinate does not
    move unless its reconstructed minimum is lower than the sampled value at the current
    angle. Early stopping: when ``n_iter_no_change`` consecutive sweeps fail to improve the
    best value by more than ``tol``, the run stops with ``converged=True``. Randomness (the
    visiting order for ``order="random"``) comes from the ``rng`` given to :meth:`minimize`.

    Parameters
    ----------
    max_iter : int, default=10
        Maximum number of sweeps over all coordinates, at least 1.
    frequency : int or "auto", default="auto"
        ``K``, the degree of ``fun`` as a trigonometric polynomial in one coordinate, at
        least 1. A squared error of circuit outputs (the loss of the Qascade learners) has
        degree ``2 R`` in a weight that enters ``R`` rotations (each counted with its integer
        slope), so 2 is exact for a weight used once, while a weight shared by several
        rotations (``share_weights`` in the QCNN, the default of ``QNNRegressor``) needs
        ``2 R``. ``"auto"`` is resolved by ``QNNRegressor`` and ``CircuitRegressor``: they
        compute ``K = 2 * max over weights of the sum of |slope|`` over the rotations the
        weight enters and fit with a clone of this optimiser that has that integer
        ``frequency`` (the object you passed is not changed). If a weight enters a gate that
        is not a Pauli rotation with an angle affine in the weight, or with a non-integer
        slope, the learner raises ``ValueError`` and asks for an integer. Calling
        :meth:`minimize` directly with ``"auto"`` raises ``ValueError``. If ``K`` is too
        small the reconstruction is only approximate and a sweep may raise the objective;
        the best iterate is still returned.
    order : {"cyclic", "random"}, default="cyclic"
        Visiting order of the coordinates in each sweep; ``"random"`` draws a fresh
        permutation per sweep.
    tol : float, default=0.0
        Minimum improvement of the best value that resets the no-change counter.
    n_iter_no_change : int or None, default=3
        Patience for early stopping, in sweeps; ``None`` disables it.

    Notes
    -----
    A parameter ``theta`` that enters the circuit through ``exp(-i theta P / 2)`` makes an
    expectation value ``a + b cos(theta) + c sin(theta)``; ``R`` such gates make it a
    trigonometric polynomial of degree ``R``, and its square one of degree ``2R``. A
    degree-``K`` polynomial has ``2K + 1`` real coefficients, which equidistant samples
    determine by a discrete Fourier transform. The minimum of the reconstruction is found on
    a dense grid of ``max(512, 64 (2K + 1))`` points followed by a bounded Brent refinement of
    every grid local minimum; this avoids the root filtering that a companion-matrix solution
    of the derivative needs near double roots, and costs no objective evaluations.

    References
    ----------
    .. [1] M. Ostaszewski, E. Grant and M. Benedetti, "Structure optimization for
       parameterized quantum circuits", Quantum 5, 391 (2021).
    .. [2] K. M. Nakanishi, K. Fujii and S. Todo, "Sequential minimal optimization for
       quantum-classical hybrid algorithms", Phys. Rev. Research 2, 043158 (2020).
    .. [3] D. Wierichs, J. Izaac, C. Wang and C. Y.-Y. Lin, "General parameter-shift rules for
       quantum gradients", Quantum 6, 677 (2022).

    Examples
    --------
    >>> import numpy as np
    >>> res = SequentialMinimizer(max_iter=1, frequency=1).minimize(
    ...     lambda x: float(-np.sum(np.cos(x - 1.0))), np.zeros(2))
    >>> bool(np.allclose(res.x, 1.0)), res.n_function_evaluations
    (True, 7)
    """

    requires_gradient: ClassVar[bool] = False

    def __init__(
        self,
        max_iter: int = 10,
        frequency: int | Literal["auto"] = "auto",
        order: Literal["cyclic", "random"] = "cyclic",
        tol: float = 0.0,
        n_iter_no_change: int | None = 3,
    ) -> None:
        self.max_iter = max_iter
        self.frequency = frequency
        self.order = order
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change

    def _validate_params(self) -> None:
        _integer(self.max_iter, "max_iter", 1)
        if not (isinstance(self.frequency, str) and self.frequency == "auto"):
            _integer(self.frequency, "frequency", 1)
        if not isinstance(self.order, str):
            raise TypeError(f"order must be 'cyclic' or 'random', got {type(self.order).__name__}.")
        if self.order not in _SEQUENTIAL_ORDERS:
            raise ValueError(f"order must be 'cyclic' or 'random', got {self.order!r}.")
        _non_negative(self.tol, "tol")
        if self.n_iter_no_change is not None:
            _integer(self.n_iter_no_change, "n_iter_no_change", 1)

    def _run(
        self,
        objective: _CountedObjective,
        x: FloatArray,
        rng: np.random.Generator,
        callback: Callback | None,
    ) -> _Outcome:
        if isinstance(self.frequency, str):
            raise ValueError(
                'frequency="auto" is resolved by the Qascade learners (QNNRegressor, '
                "CircuitRegressor) from the circuit they build: K is twice the largest number "
                "of rotations a weight enters. Used on its own, SequentialMinimizer cannot know "
                "the degree of your objective, so pass an integer frequency, for example "
                "SequentialMinimizer(frequency=2)."
            )
        tol = float(self.tol)
        patience = self.n_iter_no_change
        n_points = 2 * int(self.frequency) + 1
        offsets = 2.0 * math.pi * np.arange(n_points) / n_points
        best_x, best_value = x.copy(), math.inf
        history: list[float] = []
        no_change = 0
        converged = False
        stopped = False
        message = "Maximum number of iterations reached."
        for k in range(int(self.max_iter)):
            order = rng.permutation(x.size) if self.order == "random" else np.arange(x.size)
            for position, j in enumerate(order):
                samples = np.empty(n_points)
                for m in range(n_points):
                    probe = x.copy()
                    probe[j] += offsets[m]
                    samples[m] = objective.value(probe)
                if position == 0:
                    value = float(samples[0])
                    history.append(value)
                    no_change = 0 if value < best_value - tol else no_change + 1
                    if value < best_value:
                        best_x, best_value = x.copy(), value
                    if _notify(callback, k + 1, x, value):
                        message = "Stopped by the callback."
                        stopped = True
                    elif patience is not None and no_change >= patience:
                        converged = stopped = True
                        message = (
                            f"The best value did not improve by more than tol={tol} for "
                            f"{patience} sweeps."
                        )
                    if stopped:
                        break
                shift, minimum = _minimize_trigonometric(samples)
                if minimum < samples[0]:
                    x = x.copy()
                    x[j] += shift
            if stopped:
                break
        else:
            value = objective.value(x)
            if value < best_value:
                best_x, best_value = x.copy(), value
        return _Outcome(best_x, best_value, len(history), converged, history, message)


# --------------------------------------------------------------------------------------------
# SciPy
# --------------------------------------------------------------------------------------------

_SCIPY_METHODS = {
    "cobyla": "COBYLA",
    "cobyqa": "COBYQA",
    "nelder-mead": "Nelder-Mead",
    "powell": "Powell",
    "l-bfgs-b": "L-BFGS-B",
    "bfgs": "BFGS",
    "cg": "CG",
    "slsqp": "SLSQP",
}
_GRADIENT_METHODS = frozenset({"L-BFGS-B", "BFGS", "CG", "SLSQP"})


def _canonical_method(method: object) -> str:
    if not isinstance(method, str):
        raise TypeError(f"method must be a string, got {type(method).__name__}.")
    key = method.strip().lower()
    if key not in _SCIPY_METHODS:
        names = ", ".join(repr(name) for name in _SCIPY_METHODS.values())
        raise ValueError(f"Unsupported method {method!r}; supported methods are {names}.")
    return _SCIPY_METHODS[key]


class _RecentValues:
    """Values of the last few objective evaluations, keyed by the exact bytes of the point."""

    _CAPACITY = 8

    def __init__(self) -> None:
        self._values: dict[bytes, float] = {}

    @staticmethod
    def _key(point: ArrayLike) -> bytes:
        return np.ascontiguousarray(point, dtype=np.float64).tobytes()

    def add(self, point: ArrayLike, value: float) -> None:
        key = self._key(point)
        self._values.pop(key, None)
        self._values[key] = value
        while len(self._values) > self._CAPACITY:
            del self._values[next(iter(self._values))]

    def get(self, point: ArrayLike) -> float | None:
        return self._values.get(self._key(point))


class ScipyOptimizer(BaseOptimizer):
    """Wrapper around :func:`scipy.optimize.minimize`.

    Gradient-based methods (``"L-BFGS-B"``, ``"BFGS"``, ``"CG"``, ``"SLSQP"``) receive
    ``value_and_gradient`` with ``jac=True`` when it is given; otherwise SciPy falls back to
    finite differences through ``fun`` (each such call is counted). Gradient-free methods
    (``"COBYLA"``, ``"COBYQA"``, ``"Nelder-Mead"``, ``"Powell"``) always use ``fun``. Method names
    are case-insensitive. ``x`` and ``fun`` are SciPy's ``res.x`` and ``res.fun``; ``history`` and
    ``n_iter`` come from SciPy's per-iteration callback; ``converged`` is ``res.success`` unless
    the callback stopped the run.

    Parameters
    ----------
    method : str, default="COBYLA"
        One of the methods listed above.
    max_iter : int, default=100
        Passed as the ``maxiter`` option, at least 1.
    tol : float or None, default=None
        Passed as ``tol`` to :func:`scipy.optimize.minimize`.
    options : dict or None, default=None
        Extra solver options; must not contain ``"maxiter"`` (use ``max_iter``).

    Examples
    --------
    >>> import numpy as np
    >>> res = ScipyOptimizer("L-BFGS-B").minimize(
    ...     lambda x: float(x @ x), np.ones(3), value_and_gradient=lambda x: (float(x @ x), 2 * x))
    >>> bool(np.allclose(res.x, 0)), res.n_function_evaluations
    (True, 0)
    """

    requires_gradient: ClassVar[bool] = False

    def __init__(
        self,
        method: str = "COBYLA",
        max_iter: int = 100,
        tol: float | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> None:
        self.method = method
        self.max_iter = max_iter
        self.tol = tol
        self.options = options

    @property
    def accepts_gradient(self) -> bool:
        """Whether the chosen method uses ``value_and_gradient``.

        Examples
        --------
        >>> from qascade.optimizers import ScipyOptimizer
        >>> ScipyOptimizer(method="L-BFGS-B").accepts_gradient
        True
        >>> ScipyOptimizer(method="COBYLA").accepts_gradient
        False
        """
        return _canonical_method(self.method) in _GRADIENT_METHODS

    def _validate_params(self) -> None:
        _canonical_method(self.method)
        _integer(self.max_iter, "max_iter", 1)
        if self.tol is not None:
            _positive(self.tol, "tol")
        if self.options is not None:
            if not isinstance(self.options, Mapping):
                raise TypeError(
                    f"options must be a dict or None, got {type(self.options).__name__}."
                )
            if "maxiter" in self.options:
                raise ValueError("Do not pass 'maxiter' in options; set max_iter instead.")

    def _run(
        self,
        objective: _CountedObjective,
        x: FloatArray,
        rng: np.random.Generator,
        callback: Callback | None,
    ) -> _Outcome:
        method = _canonical_method(self.method)
        options = dict(self.options or {})
        options["maxiter"] = int(self.max_iter)
        history: list[float] = []
        stopped = False
        latest: list[tuple[FloatArray, float]] = []
        recent = _RecentValues()

        def recorded_value(point: FloatArray) -> float:
            value = objective.value(point)
            recent.add(point, value)
            return value

        def recorded_value_and_gradient(point: FloatArray) -> tuple[float, FloatArray]:
            value, gradient = objective.value_and_gradient(point)
            recent.add(point, value)
            return value, gradient

        def scipy_callback(intermediate_result: Any) -> None:
            nonlocal stopped
            if hasattr(intermediate_result, "fun"):
                # SciPy passes an OptimizeResult to this callback for the method in use.
                value = float(intermediate_result.fun)
                current = np.asarray(intermediate_result.x, dtype=np.float64)
            else:
                # Older SciPy passes only the current point. Use the value of the most recent
                # evaluation at that point, and evaluate once only when it is not known.
                current = np.asarray(intermediate_result, dtype=np.float64)
                known = recent.get(current)
                value = objective.value(current) if known is None else known
            history.append(value)
            latest.append((current, value))
            if _notify(callback, len(history), current, value):
                stopped = True
                raise StopIteration

        tol = None if self.tol is None else float(self.tol)
        try:
            if method in _GRADIENT_METHODS and objective.has_gradient:
                result = _scipy_minimize(
                    recorded_value_and_gradient,
                    x,
                    jac=True,
                    method=method,
                    tol=tol,
                    options=options,
                    callback=scipy_callback,
                )
            else:
                result = _scipy_minimize(
                    recorded_value,
                    x,
                    method=method,
                    tol=tol,
                    options=options,
                    callback=scipy_callback,
                )
        except StopIteration:
            # Before SciPy 1.17 some methods (COBYLA, SLSQP) re-raise the callback's StopIteration
            # instead of returning; the last point seen is the result.
            if not stopped:
                raise
            point, value = latest[-1]
            return _Outcome(
                point.copy(), value, len(history), False, history, "Stopped by the callback."
            )
        converged = bool(result.success) and not stopped
        message = "Stopped by the callback." if stopped else str(result.message)
        return _Outcome(
            np.asarray(result.x, dtype=np.float64).copy(),
            float(result.fun),
            len(history),
            converged,
            history,
            message,
        )


# --------------------------------------------------------------------------------------------
# factory
# --------------------------------------------------------------------------------------------

_OPTIMIZER_FACTORIES: dict[str, Callable[[], BaseOptimizer]] = {
    "adam": Adam,
    "spsa": SPSA,
    "sequential": SequentialMinimizer,
    "rotosolve": SequentialMinimizer,
    "cobyla": lambda: ScipyOptimizer(method="COBYLA"),
    "lbfgs": lambda: ScipyOptimizer(method="L-BFGS-B"),
}


def get_optimizer(name_or_instance: str | BaseOptimizer, **overrides: Any) -> BaseOptimizer:
    """Build a validated optimiser from a name or an existing instance.

    Parameters
    ----------
    name_or_instance : str or BaseOptimizer
        ``"adam"``, ``"spsa"``, ``"sequential"`` (alias ``"rotosolve"``), ``"cobyla"`` or
        ``"lbfgs"`` (case-insensitive), or an optimiser instance, which is cloned (the original
        is never modified).
    **overrides
        Parameter values to set. An override whose value is ``None`` is always ignored
        (``None`` means "keep the optimiser's own setting"), whether or not the optimiser has
        that parameter. A non-``None`` override for a parameter the optimiser does not have
        raises ``TypeError``.

    Returns
    -------
    BaseOptimizer
        A new optimiser with valid parameters.

    Raises
    ------
    ValueError
        For an unknown name or invalid parameter values.
    TypeError
        For an unsupported type or an override the optimiser does not accept.

    Examples
    --------
    >>> get_optimizer("Adam", max_iter=20, perturbation=None)
    Adam(max_iter=20)
    >>> get_optimizer(SPSA(max_iter=5), learning_rate=0.3)
    SPSA(learning_rate=0.3, max_iter=5)
    """
    optimizer: BaseOptimizer
    if isinstance(name_or_instance, str):
        key = name_or_instance.strip().lower()
        if key not in _OPTIMIZER_FACTORIES:
            names = ", ".join(repr(name) for name in _OPTIMIZER_FACTORIES)
            raise ValueError(
                f"Unknown optimizer {name_or_instance!r}; available names are {names}, or pass "
                "an optimizer instance."
            )
        optimizer = _OPTIMIZER_FACTORIES[key]()
    elif isinstance(name_or_instance, BaseOptimizer):
        optimizer = clone(name_or_instance)
    else:
        raise TypeError(
            "optimizer must be a name or a BaseOptimizer instance, got "
            f"{type(name_or_instance).__name__}."
        )
    valid = optimizer.get_params(deep=False)
    updates = {}
    for key, value in overrides.items():
        if value is None:
            continue
        if key not in valid:
            raise TypeError(
                f"{type(optimizer).__name__} has no parameter {key!r}; valid parameters are "
                f"{sorted(valid)}. Pass {key}=None (or omit it) for optimizers without it."
            )
        updates[key] = value
    optimizer.set_params(**updates)
    optimizer._validate_params()
    return optimizer
