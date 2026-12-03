# mypy: allow-subclassing-any
"""Gradient-boosted ensembles of small regressors, by default quantum convolutional networks.

:class:`QNNBoostRegressor` and :class:`QNNBoostClassifier` implement Friedman-style
functional gradient boosting::

    F_0(x)  = argmin_c sum_i w_i L(y_i, c)
    r_i     = -dL(y_i, F)/dF at F = F_{m-1}(x_i)                    (pseudo-residuals)
    h_m     = weak learner fitted to (x_i, r_i) on a row and feature subsample
    gamma_m = argmin_g sum_i w_i L(y_i, F_{m-1}(x_i) + g h_m(x_i))  (line search)
    F_m(x)  = F_{m-1}(x) + learning_rate * gamma_m * h_m(x)

The weak learner is any scikit-learn regressor. With ``weak_learner=None`` it is a
``qascade.learners.QNNRegressor`` with its default settings; configure it by passing
``weak_learner=QNNRegressor(n_qubits=6, max_iter=50)``. A classical regressor such as
``DecisionTreeRegressor(max_depth=2)`` gives a like-for-like classical control under
identical boosting logic.

The first line of this module tells mypy that subclassing scikit-learn classes is fine:
scikit-learn ships no type information, so its base classes are ``Any`` to the type checker.
"""

from __future__ import annotations

import copy
import importlib
import logging
import time
import warnings
from collections.abc import Callable, Iterator, Sequence
from functools import reduce
from numbers import Integral, Real
from operator import add
from os import PathLike
from typing import TYPE_CHECKING, Any, ClassVar, Self, TypeVar, cast

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, _fit_context, clone
from sklearn.model_selection import train_test_split
from sklearn.tree import BaseDecisionTree
from sklearn.utils._param_validation import (
    HasMethods,
    Hidden,
    Interval,
    RealNotInt,
    StrOptions,
)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import (
    _check_sample_weight,
    check_is_fitted,
    has_fit_parameter,
    validate_data,
)

from qascade.losses import BaseLoss, SquaredError, get_loss

if TYPE_CHECKING:  # annotation-only imports: they would load Qiskit with this module
    from qiskit.primitives import BaseEstimatorV2

    from qascade._typing import PassManagerLike, WeakLearnerLike
    from qascade.execution import ExpectationEngine, ResourceUsage
    from qascade.optimizers import BaseOptimizer

__all__ = ["QNNBoostClassifier", "QNNBoostRegressor", "expected_failed_checks"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]

_F = TypeVar("_F", bound=Callable[..., Any])

#: Spawn-key prefixes of the per-fit seed sequence (see ``_BaseQNNBoost`` Notes).
_STAGE_KEY = 0
_SPLIT_KEY = 1
_MAX_SEED = 2**31 - 1


def _fit_context_typed(func: _F) -> _F:
    """Typed wrapper of scikit-learn's (untyped) ``_fit_context`` decorator."""
    return cast(_F, _fit_context(prefer_skip_nested_validation=False)(func))


def expected_failed_checks(estimator: Any) -> dict[str, str]:
    """Scikit-learn estimator checks that the boosted estimators are known not to pass.

    Use it with :func:`sklearn.utils.estimator_checks.parametrize_with_checks` or
    :func:`sklearn.utils.estimator_checks.check_estimator`::

        parametrize_with_checks(
            [QNNBoostRegressor(weak_learner=DecisionTreeRegressor(max_depth=3))],
            expected_failed_checks=expected_failed_checks,
        )

    Parameters
    ----------
    estimator : estimator instance
        A :class:`QNNBoostRegressor` or :class:`QNNBoostClassifier`.

    Returns
    -------
    dict
        Maps check names to the reason the check fails.

    Notes
    -----
    ``check_non_transformer_estimators_n_iter`` expects every estimator with a ``max_iter``
    parameter to report ``n_iter_``. The boosters still carry ``max_iter`` as a parameter
    deprecated in 0.2 (it forwards to the default QCNN learner), but it is not an iteration
    limit of the booster, so an ``n_iter_`` would be misleading; the number of fitted stages
    is ``n_estimators_``, as in scikit-learn's ``GradientBoostingRegressor``. The excusal goes
    when the parameter is removed in 1.0.

    ``check_class_weight_classifiers`` (classifier with an explicit ``weak_learner`` only)
    sets ``max_iter``, which cannot be combined with ``weak_learner`` while it is deprecated.

    ``check_sample_weight_equivalence_on_dense_data`` is excused for both boosters when the
    weak learner is a decision tree. Pseudo-residuals are not integers, so the weighted and
    the repeated fit accumulate the tree's split criterion with different rounding, and
    splits that tie exactly on the training rows (common with 15 samples and 30 features)
    are then broken differently. The trees agree on every training row but not on the
    zero-weight rows that the check also predicts; a single ``DecisionTreeRegressor`` fitted
    to the same non-integer targets fails the check in the same way. With a tie-free learner
    such as ``Ridge`` both boosters pass it. Whether a tie occurs depends on the platform's
    floating-point arithmetic: on the check's fixed data the classifier passes on Linux and
    Windows but fails on macOS (arm64), so the check can pass or fail.

    Examples
    --------
    >>> from qascade.boosting import QNNBoostRegressor, expected_failed_checks
    >>> sorted(expected_failed_checks(QNNBoostRegressor()))
    ['check_non_transformer_estimators_n_iter']
    """
    failed = {
        "check_non_transformer_estimators_n_iter": (
            "max_iter is a deprecated forwarding parameter of the default QCNN learner, not "
            "an iteration limit of the booster; the number of stages is n_estimators_."
        )
    }
    tree_learner = isinstance(getattr(estimator, "weak_learner", None), BaseDecisionTree)
    if tree_learner:
        reason = (
            "Tree weak learners break exact split ties by floating-point rounding, which "
            "differs between weighted and repeated non-integer pseudo-residuals; the trees "
            "then disagree on rows that were not in the fit."
        )
        failed["check_sample_weight_equivalence_on_dense_data"] = reason
    if hasattr(estimator, "class_weight") and getattr(estimator, "weak_learner", None) is not None:
        failed["check_class_weight_classifiers"] = (
            "the check sets max_iter, a deprecated forwarding parameter that cannot be "
            "combined with weak_learner; class_weight is tested directly in test_boosting.py."
        )
    return failed


_logger = logging.getLogger("qascade.boosting")


def _sum_usage(estimators: Sequence[Sequence[Any]]) -> Any:
    usages = [
        usage
        for stage in estimators
        for est in stage
        if (usage := getattr(est, "usage_", None)) is not None
    ]
    return reduce(add, usages[1:], copy.deepcopy(usages[0])) if usages else None


def _accumulate(
    init: FloatArray, outputs: Sequence[FloatArray], weights: ArrayLike, n_samples: int
) -> FloatArray:
    """``init + sum_j outputs[j] * weights[j]``, summed in stage order.

    Every raw prediction in this module (during fit, in ``predict`` and in the staged
    methods) goes through this function or through the same sequence of in-place additions,
    so the floating-point results agree bit for bit.
    """
    w = np.asarray(weights, dtype=np.float64)
    raw = np.tile(init, (n_samples, 1))
    for j, out in enumerate(outputs):
        raw += out * w[j]
    return raw


def _validated_prediction(learner: Any, X: FloatArray, n_outputs: int | None = None) -> FloatArray:
    """Predictions of a learner: shape ``(n,)``, or ``(n, n_outputs)`` for a shared stage."""
    pred = np.asarray(learner.predict(X), dtype=np.float64)
    if n_outputs is not None:
        if pred.shape != (X.shape[0], n_outputs):
            raise ValueError(
                f"The shared-output learner {type(learner).__name__} returned predictions of "
                f"shape {pred.shape}; expected {(X.shape[0], n_outputs)}."
            )
    else:
        if pred.ndim == 2 and pred.shape[1] == 1:
            pred = pred[:, 0]
        if pred.shape != (X.shape[0],):
            raise ValueError(
                f"The weak learner {type(learner).__name__} returned predictions of shape "
                f"{pred.shape} for {X.shape[0]} samples; a single-output regressor is required."
            )
    if not np.all(np.isfinite(pred)):
        raise ValueError(
            f"The weak learner {type(learner).__name__} returned NaN or infinite predictions."
        )
    return pred


def _executions(learner: Any) -> int:
    usage = getattr(learner, "usage_", None)
    return 0 if usage is None else int(usage.circuit_executions)


#: Default of the learner parameters deprecated in 0.2 (scikit-learn's convention).
_DEPRECATED = "deprecated"
_DEPRECATED_CONSTRAINT = Hidden(StrOptions({_DEPRECATED}))

#: Learner parameters the boosters took in 0.1; configure ``weak_learner`` instead.
_DEPRECATED_LEARNER_PARAMS = (
    "n_qubits",
    "depth",
    "conv_reps",
    "share_weights",
    "feature_map",
    "ansatz",
    "optimizer",
    "max_iter",
    "estimator",
    "pass_manager",
    "precision",
)

_COMMON_CONSTRAINTS: dict[str, Any] = {
    "n_estimators": [Interval(Integral, 1, None, closed="left")],
    "learning_rate": [Interval(Real, 0.0, None, closed="neither")],
    "subsample": [Interval(Real, 0.0, 1.0, closed="right")],
    "max_features": [
        None,
        Interval(Integral, 1, None, closed="left"),
        Interval(RealNotInt, 0.0, 1.0, closed="right"),
        StrOptions({"sqrt"}),
    ],
    "weak_learner": [None, HasMethods(["fit", "predict"])],
    "n_qubits": [_DEPRECATED_CONSTRAINT, Interval(Integral, 2, None, closed="left")],
    "depth": [_DEPRECATED_CONSTRAINT, None, Interval(Integral, 1, None, closed="left")],
    "conv_reps": [_DEPRECATED_CONSTRAINT, Interval(Integral, 1, None, closed="left")],
    "share_weights": [_DEPRECATED_CONSTRAINT, "boolean"],
    "feature_map": "no_validation",
    "ansatz": "no_validation",
    "optimizer": "no_validation",
    "max_iter": [_DEPRECATED_CONSTRAINT, Interval(Integral, 0, None, closed="left")],
    "estimator": "no_validation",
    "pass_manager": "no_validation",
    "precision": [_DEPRECATED_CONSTRAINT, None, Interval(Real, 0.0, None, closed="left")],
    "line_search": ["boolean"],
    "corrective": ["boolean"],
    "corrective_l2": [Interval(Real, 0.0, None, closed="left")],
    "validation_fraction": [Interval(Real, 0.0, 1.0, closed="neither")],
    "n_iter_no_change": [None, Interval(Integral, 1, None, closed="left")],
    "tol": [Interval(Real, 0.0, None, closed="left")],
    "max_circuit_executions": [None, Interval(Integral, 0, None, closed="left")],
    "warm_start": ["boolean"],
    "n_jobs": [None, Integral],
    "random_state": ["random_state"],
    "verbose": ["verbose"],
}


class _BaseQNNBoost(BaseEstimator):
    """Shared implementation of the boosted regressor and classifier (private).

    Notes
    -----
    Seeding. At the first ``fit`` (and every ``fit`` without ``warm_start``) one integer
    *entropy* is fixed: ``random_state`` itself if it is an int, one draw from it if it is a
    ``RandomState``, fresh OS entropy if it is ``None``. Stage ``m`` then uses its own generator
    ``default_rng(SeedSequence(entropy, spawn_key=(0, m)))`` for, in this order, the row
    subsample, the feature subset of each output column and the ``random_state`` of each
    learner of the stage; the validation split uses ``spawn_key=(1,)``. A stage's randomness
    therefore depends only on its index, which makes ``warm_start`` continuation identical to a
    single longer fit and makes results independent of ``n_jobs``.
    """

    _classification: bool = False

    # Fitted attributes, declared for the type checker only (no class-level values, so
    # ``hasattr`` and ``check_is_fitted`` behave as usual).
    loss_: BaseLoss
    n_estimators_: int
    estimators_: list[list[WeakLearnerLike]]
    estimator_features_: list[list[IntArray]]
    estimator_weights_: FloatArray
    estimator_weights_history_: list[FloatArray] | None
    init_raw_prediction_: FloatArray
    train_score_: FloatArray
    validation_score_: FloatArray | None
    oob_improvement_: FloatArray | None
    usage_: ResourceUsage | None
    n_circuit_executions_: int
    n_features_in_: int
    classes_: NDArray[Any]
    _seed_entropy: int
    _stage_reductions: FloatArray
    _training_executions: int
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        **_COMMON_CONSTRAINTS,
        "loss": [
            StrOptions({"squared_error", "absolute_error", "huber", "quantile", "poisson"}),
            BaseLoss,
        ],
    }

    def __init__(
        self,
        *,
        loss: str | BaseLoss = "squared_error",
        n_estimators: int = 20,
        learning_rate: float = 0.3,
        subsample: float = 1.0,
        max_features: int | float | str | None = None,
        weak_learner: WeakLearnerLike | None = None,
        n_qubits: int | str = _DEPRECATED,
        depth: int | str = _DEPRECATED,
        conv_reps: int | str = _DEPRECATED,
        share_weights: bool | str = _DEPRECATED,
        feature_map: str | Callable[..., Any] = _DEPRECATED,
        ansatz: str | Callable[..., Any] = _DEPRECATED,
        optimizer: str | BaseOptimizer = _DEPRECATED,
        max_iter: int | str = _DEPRECATED,
        estimator: BaseEstimatorV2 | ExpectationEngine | str | None = _DEPRECATED,
        pass_manager: PassManagerLike | str | None = _DEPRECATED,
        precision: float | str | None = _DEPRECATED,
        line_search: bool = True,
        corrective: bool = False,
        corrective_l2: float = 1e-6,
        validation_fraction: float = 0.1,
        n_iter_no_change: int | None = None,
        tol: float = 1e-4,
        max_circuit_executions: int | None = None,
        warm_start: bool = False,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int = 0,
    ) -> None:
        self.loss = loss
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.max_features = max_features
        self.weak_learner = weak_learner
        self.n_qubits = n_qubits
        self.depth = depth
        self.conv_reps = conv_reps
        self.share_weights = share_weights
        self.feature_map = feature_map
        self.ansatz = ansatz
        self.optimizer = optimizer
        self.max_iter = max_iter
        self.estimator = estimator
        self.pass_manager = pass_manager
        self.precision = precision
        self.line_search = line_search
        self.corrective = corrective
        self.corrective_l2 = corrective_l2
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.max_circuit_executions = max_circuit_executions
        self.warm_start = warm_start
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------ tags

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = False
        tags.input_tags.allow_nan = False
        tags.target_tags.multi_output = False
        tags.target_tags.single_output = True
        return tags

    # ------------------------------------------------------------------ hooks

    def _encode_targets(self, y: NDArray[Any], sample_weight: FloatArray, warm: bool) -> FloatArray:
        """Validate ``y`` and return it as floats (class indices for classifiers)."""
        return np.asarray(y, dtype=np.float64)

    def _make_loss(self) -> BaseLoss:
        raise NotImplementedError  # each booster builds its own loss

    def _apply_class_weight(self, y: NDArray[Any], sample_weight: FloatArray) -> FloatArray:
        """Return the sample weights used for training (class weights go here)."""
        return sample_weight

    def _encode_val_targets(self, y: NDArray[Any]) -> FloatArray:
        """Validate the targets of a user-supplied validation set and return them as floats."""
        return np.asarray(y, dtype=np.float64)

    # ------------------------------------------------------------------ learners

    def _set_deprecated_learner_params(self) -> dict[str, Any]:
        """Return the deprecated learner parameters that were set, by name."""
        given = {}
        for name in _DEPRECATED_LEARNER_PARAMS:
            value = getattr(self, name)
            if not (isinstance(value, str) and value == _DEPRECATED):
                given[name] = value
        return given

    def _make_default_learner(self) -> Any:
        """Build the default ``qascade.learners.QNNRegressor`` (imported lazily).

        Deprecated learner parameters that were set are forwarded, with one ``FutureWarning``;
        everything else keeps the learner's own default.
        """
        try:
            module = importlib.import_module("qascade.learners")
            qcnn_regressor = module.QNNRegressor
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                "weak_learner=None uses qascade.learners.QNNRegressor, which could not be "
                f"imported ({exc}). Pass any scikit-learn regressor instead, for example "
                "weak_learner=DecisionTreeRegressor(max_depth=2)."
            ) from exc
        given = self._set_deprecated_learner_params()
        if given:
            names = ", ".join(given)
            replacement = ", ".join(f"{name}={value!r}" for name, value in given.items())
            subject = "parameter" if len(given) == 1 else "parameters"
            verb = "was" if len(given) == 1 else "were"
            cls_name = type(self).__name__
            warnings.warn(
                f"The {subject} {names} of {cls_name} {verb} deprecated in qascade 0.2 and "
                "will be removed in 1.0. Configure the learner instead: "
                f"{cls_name}(weak_learner=QNNRegressor({replacement})).",
                FutureWarning,
                stacklevel=4,
            )
        return qcnn_regressor(**given)

    def _check_no_deprecated_with_learner(self) -> None:
        """Raise if a deprecated learner parameter is set next to an explicit learner."""
        given = self._set_deprecated_learner_params()
        if given:
            names = ", ".join(given)
            raise ValueError(
                f"{names} (deprecated in qascade 0.2) cannot be combined with weak_learner: "
                f"{type(self).__name__} would ignore them. Set them on the learner instead, "
                "for example weak_learner=QNNRegressor(n_qubits=6)."
            )

    def _resolve_max_features(self, learner: Any, n_features: int) -> int:
        """Return the number of features each learner sees (see ``max_features``)."""
        capacity = getattr(learner, "feature_capacity", None)
        cap = n_features if capacity is None else max(1, min(int(capacity), n_features))
        mf: Any = self.max_features
        if mf is None:
            return cap
        if mf == "sqrt":
            return min(max(1, int(np.sqrt(n_features))), cap)
        if isinstance(mf, Integral):
            n_max = int(mf)
            if n_max > n_features:
                raise ValueError(
                    f"max_features={mf} is larger than the number of features ({n_features})."
                )
            if n_max > cap:
                raise ValueError(
                    f"max_features={mf} exceeds the weak learner's feature_capacity "
                    f"({capacity}); use max_features<={cap} or a learner with more qubits."
                )
            return n_max
        return min(max(1, int(float(mf) * n_features)), cap)

    def _parallel(self, func: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:
        if self.n_jobs in (None, 1) or len(items) <= 1:
            return [func(item) for item in items]
        return list(
            Parallel(n_jobs=self.n_jobs, backend="threading")(delayed(func)(i) for i in items)
        )

    def _stage_outputs(self, X: FloatArray) -> list[FloatArray]:
        """Evaluate every fitted learner on ``X``: one ``(n_samples, K)`` array per stage."""
        n_stages = len(self.estimators_)
        k_out = self.loss_.n_outputs
        if X.shape[0] == 0:
            return [np.zeros((0, k_out)) for _ in range(n_stages)]
        shared = self._shared_stages()
        pairs = [(j, k) for j in range(n_stages) for k in range(len(self.estimators_[j]))]

        def predict_one(pair: tuple[int, int]) -> FloatArray:
            j, k = pair
            return _validated_prediction(
                self.estimators_[j][k],
                X[:, self.estimator_features_[j][k]],
                k_out if shared else None,
            )

        preds = self._parallel(predict_one, pairs)
        if shared:  # one learner per stage, whose predictions are the stage's K outputs
            return list(preds)
        return [np.column_stack(preds[j * k_out : (j + 1) * k_out]) for j in range(n_stages)]

    def _shared_stages(self) -> bool:
        """Whether the fitted stages hold one multi-output learner each (``"shared"`` mode)."""
        return bool(getattr(self, "_shared_outputs", False))

    def _wants_shared(self, loss: BaseLoss) -> bool:
        """Whether this fit uses one multi-output learner per stage (classifier option)."""
        return getattr(self, "multiclass", "independent") == "shared" and loss.n_outputs > 1

    def _make_shared_template(self, template: Any, n_outputs: int) -> Any:
        """Build the private multi-output learner of ``multiclass="shared"`` from a template."""
        from qascade.learners import QNNRegressor, _SharedOutputQNNRegressor

        if type(template) is not QNNRegressor:
            raise ValueError(
                f"multiclass='shared' needs weak_learner=None or a QNNRegressor (its settings "
                f"are copied into a learner with {n_outputs} outputs); got "
                f"{type(template).__name__}. Use multiclass='independent' for other learners."
            )
        params = template.get_params(deep=False)
        return _SharedOutputQNNRegressor(**{**params, "n_outputs": n_outputs})

    def _draw_entropy(self) -> int:
        rs: Any = self.random_state
        if rs is None:
            return int(cast(int, np.random.SeedSequence().entropy))
        if isinstance(rs, Integral):
            return int(rs)
        return int(rs.randint(_MAX_SEED))

    def _stage_rng(self, stage: int) -> np.random.Generator:
        return np.random.default_rng(
            np.random.SeedSequence(self._seed_entropy, spawn_key=(_STAGE_KEY, stage))
        )

    def _split(self, n_samples: int, y: FloatArray) -> tuple[IntArray, IntArray]:
        if self.n_iter_no_change is None:
            return np.arange(n_samples), np.zeros(0, dtype=np.intp)
        seed_seq = np.random.SeedSequence(self._seed_entropy, spawn_key=(_SPLIT_KEY,))
        seed = int(np.random.default_rng(seed_seq).integers(_MAX_SEED))
        try:
            train, val = train_test_split(
                np.arange(n_samples),
                test_size=self.validation_fraction,
                random_state=seed,
                stratify=y if self._classification else None,
            )
        except ValueError as exc:
            raise ValueError(
                f"The validation split for early stopping failed with {n_samples} samples and "
                f"validation_fraction={self.validation_fraction}. Use more samples, a different "
                "validation_fraction, or turn off early stopping with n_iter_no_change=None."
            ) from exc
        return np.sort(train), np.sort(val)

    def _total_executions(self, estimators: Sequence[Sequence[Any]]) -> int:
        return sum(_executions(est) for stage in estimators for est in stage)

    # ------------------------------------------------------------------ fit

    @_fit_context_typed
    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        monitor: Callable[[int, Any, dict[str, Any]], Any] | None = None,
        *,
        X_val: ArrayLike | None = None,
        y_val: ArrayLike | None = None,
        sample_weight_val: ArrayLike | None = None,
    ) -> Self:
        """Fit the boosted ensemble.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training inputs.
        y : array-like of shape (n_samples,)
            Targets (regression) or class labels (classification).
        sample_weight : array-like of shape (n_samples,), default=None
            Non-negative sample weights; ``None`` gives unit weights. They enter the initial
            prediction, the losses, the line search and (when the weak learner's ``fit``
            accepts it) every weak-learner fit.
        monitor : callable or None, default=None
            Called as ``monitor(i, self, info)`` after every fitted stage, where ``i`` is the
            0-based index of the stage just fitted and ``info`` is a dict with the keys
            ``"stage"`` (``i + 1``, the number of stages so far), ``"train_loss"``,
            ``"validation_loss"`` (``None`` without early stopping), ``"oob_improvement"``
            (``None`` unless ``subsample < 1``), ``"n_circuit_executions"`` (spent in ``fit``
            calls so far) and ``"elapsed_seconds"`` (since this ``fit`` call started). A true
            return value stops fitting after that stage. While ``monitor`` runs, ``self`` is a
            valid fitted model of the stages so far: ``predict``, ``staged_predict``,
            ``train_score_``, ``n_circuit_executions_``, ``usage_`` and ``save_model`` all work.
            With early stopping, those stages are not yet cut back to the best validation
            score; that happens when ``fit`` ends, as it does when ``monitor`` stops the fit.
            This follows scikit-learn's ``GradientBoostingRegressor.fit(monitor=...)``, except
            that it passes this documented dict instead of ``locals()``. Do not change the
            model from inside ``monitor``.
        X_val : array-like of shape (n_val, n_features), default=None
            Validation inputs for early stopping, as in scikit-learn's
            ``HistGradientBoosting*.fit``. Must be given together with ``y_val`` and needs
            early stopping (``n_iter_no_change`` not ``None``), otherwise a ``ValueError`` is
            raised. When given, no internal split is made: all of ``X`` is used for training and
            ``validation_fraction`` is ignored. It gets the same feature checks as ``X``.
        y_val : array-like of shape (n_val,), default=None
            Validation targets. For the classifier every label must be one of ``classes_``.
        sample_weight_val : array-like of shape (n_val,), default=None
            Non-negative validation weights; ``None`` gives unit weights. Only allowed together
            with ``X_val`` and ``y_val``. ``class_weight`` is not applied to a user-supplied
            validation set (scikit-learn does the same); fold it into ``sample_weight_val`` if
            wanted.

            With ``warm_start=True`` the validation scores of the stages fitted earlier are
            recomputed on the validation set of the current call (the internal split, or the
            one passed), and the early-stopping counter is replayed on those scores, so
            ``validation_score_`` always refers to the data of the latest ``fit`` call.

        Returns
        -------
        self : object
            The fitted estimator.
        """
        if monitor is not None and not callable(monitor):
            raise TypeError(f"monitor must be None or callable, got {type(monitor).__name__}.")
        warm = bool(self.warm_start) and hasattr(self, "estimators_")
        X_arr, y_arr = validate_data(
            self,
            X,
            y,
            reset=not warm,
            dtype=np.float64,
            y_numeric=not self._classification,
        )
        sw = _check_sample_weight(sample_weight, X_arr, dtype=np.float64, ensure_non_negative=True)
        y_enc = self._encode_targets(y_arr, sw, warm)
        sw = self._apply_class_weight(y_arr, sw)
        early = self.n_iter_no_change is not None
        user_val = X_val is not None or y_val is not None
        if user_val:
            if y_val is None:
                raise ValueError("X_val is provided, but y_val was not provided.")
            if X_val is None:
                raise ValueError("y_val is provided, but X_val was not provided.")
            if not early:
                raise ValueError(
                    "X_val and y_val are passed to fit while early stopping is off. Set "
                    "n_iter_no_change to an integer to use them."
                )
            X_val_arr, y_val_arr = validate_data(
                self,
                X_val,
                y_val,
                reset=False,
                dtype=np.float64,
                y_numeric=not self._classification,
            )
            y_val_enc = self._encode_val_targets(y_val_arr)
            sw_val = _check_sample_weight(
                sample_weight_val, X_val_arr, dtype=np.float64, ensure_non_negative=True
            )
        elif sample_weight_val is not None:
            raise ValueError("sample_weight_val is given without X_val and y_val.")

        if warm:
            if self.n_estimators < self.n_estimators_:
                raise ValueError(
                    f"n_estimators={self.n_estimators} must be at least the number of fitted "
                    f"stages ({self.n_estimators_}) when warm_start=True. Set "
                    "warm_start=False to fit a smaller model from scratch."
                )
            loss = self.loss_
            if self._wants_shared(loss) != self._shared_stages():
                previous = "shared" if self._shared_stages() else "independent"
                raise ValueError(
                    f"multiclass={getattr(self, 'multiclass', 'independent')!r} differs from the "
                    f"previous fit, whose stages are {previous}; the learners of a warm-started "
                    "model cannot change layout. Set warm_start=False or restore multiclass."
                )
        else:
            loss = self._make_loss()
            self._seed_entropy = self._draw_entropy()

        if user_val:
            X_tr, y_tr, sw_tr = X_arr, y_enc, sw
            X_va, y_va, sw_va = X_val_arr, y_val_enc, sw_val
        else:
            train_idx, val_idx = self._split(X_arr.shape[0], y_enc)
            X_tr, y_tr, sw_tr = X_arr[train_idx], y_enc[train_idx], sw[train_idx]
            X_va, y_va, sw_va = X_arr[val_idx], y_enc[val_idx], sw[val_idx]
        if not sw_tr.sum() > 0 or (early and not sw_va.sum() > 0):
            raise ValueError(
                "The training or validation part of the data has zero total sample weight "
                "(at least one non-zero weight is needed); use larger sample weights, more "
                "data or a different validation_fraction "
                "(or a different validation set)."
            )

        if self.weak_learner is None:
            template = self._make_default_learner()
        else:
            self._check_no_deprecated_with_learner()
            template = self.weak_learner
        if self._wants_shared(loss):
            template = self._make_shared_template(template, loss.n_outputs)
        supports_sw = has_fit_parameter(template, "sample_weight")
        if not supports_sw and not np.all(sw_tr == sw_tr[0]):
            raise ValueError(
                f"The weak learner {type(template).__name__} does not accept sample_weight in "
                "fit, but non-uniform sample weights were given. Use a weak learner whose fit "
                "supports sample_weight, or fit without sample weights."
            )
        has_rs = "random_state" in template.get_params(deep=False)
        n_features = X_arr.shape[1]
        n_sub = self._resolve_max_features(template, n_features)

        if not warm:
            self.loss_ = loss
            self.init_raw_prediction_ = np.asarray(
                loss.init_raw_prediction(y_tr, sw_tr), dtype=np.float64
            )
            self._shared_outputs = self._wants_shared(loss)
            self.estimators_ = []
            self.estimator_features_ = []
            self.estimator_weights_ = np.zeros((0, loss.n_outputs))
            self.estimator_weights_history_ = None
            self.train_score_ = np.zeros(0)
            self.oob_improvement_ = None
            self._stage_reductions = np.zeros(0)
            self._training_executions = 0
        self._fit_stages(
            loss,
            template,
            supports_sw,
            has_rs,
            n_sub,
            X_tr,
            y_tr,
            sw_tr,
            X_va,
            y_va,
            sw_va,
            monitor,
        )
        return self

    def _emit(self, message: str) -> None:
        """Send a progress message to the ``qascade.boosting`` logger and print it if verbose."""
        _logger.info("%s", message)
        if self.verbose > 0:
            print(message)

    def _fit_stages(
        self,
        loss: BaseLoss,
        template: Any,
        pass_sw: bool,
        has_rs: bool,
        n_sub: int,
        X_tr: FloatArray,
        y_tr: FloatArray,
        sw_tr: FloatArray,
        X_va: FloatArray,
        y_va: FloatArray,
        sw_va: FloatArray,
        monitor: Callable[[int, Any, dict[str, Any]], Any] | None = None,
    ) -> None:
        early = self.n_iter_no_change is not None
        k_out = loss.n_outputs
        shared = self._shared_stages()
        # Learners per stage: one per output, or a single multi-output learner when shared.
        n_learners = 1 if shared else k_out
        n_tr, n_va = X_tr.shape[0], X_va.shape[0]
        n_features = X_tr.shape[1]
        init = self.init_raw_prediction_
        all_rows = np.arange(n_tr)
        all_features = np.arange(n_features)

        # State carried over from a previous fit (warm start) or empty.
        estimators: list[list[Any]] = list(self.estimators_)
        features: list[list[IntArray]] = list(self.estimator_features_)
        weights: list[FloatArray] = [row.copy() for row in self.estimator_weights_]
        history: list[FloatArray] | None = (
            None
            if self.estimator_weights_history_ is None
            else list(self.estimator_weights_history_)
        )
        if self.corrective and history is None:
            history = [np.array(weights[: m + 1]) for m in range(len(weights))]
        n_old = len(estimators)
        # The budget counts what ``fit`` calls spend, not what ``predict`` calls made in between
        # (learners keep counting those in their live ``usage_``). So measure the growth of the
        # summed learner usage from here on and add it to the total of earlier fits. Models saved
        # before this attribute existed fall back to their live total at this point.
        live_at_start = self._total_executions(estimators)
        prior_executions: int = getattr(self, "_training_executions", live_at_start)

        def spent_in_fit() -> int:
            return prior_executions + self._total_executions(estimators) - live_at_start

        train_scores: list[float] = [float(v) for v in self.train_score_]
        old_oob = self.oob_improvement_
        oob: list[float] = [float(v) for v in old_oob] if old_oob is not None else [np.nan] * n_old
        reductions: list[float] = [float(v) for v in self._stage_reductions]
        outputs_tr = self._stage_outputs(X_tr) if n_old else []
        outputs_va = self._stage_outputs(X_va) if (n_old and early) else []
        raw_tr = _accumulate(init, outputs_tr, np.array(weights).reshape(-1, k_out), n_tr)
        raw_va = _accumulate(init, outputs_va, np.array(weights).reshape(-1, k_out), n_va)

        val_scores: list[float] = []
        best_val = np.inf
        no_improvement = 0
        if early:
            for m in range(n_old):
                w_m = history[m] if history is not None else np.array(weights[: m + 1])
                raw_m = _accumulate(init, outputs_va[: m + 1], w_m, n_va)
                val_scores.append(loss.loss(y_va, raw_m, sw_va))
            # Replay the early-stopping counter over the stages already fitted, so a resumed
            # fit continues exactly where a single fit would be.
            best_val = loss.loss(y_va, np.tile(init, (n_va, 1)), sw_va)
            for v in val_scores:
                no_improvement = 0 if v < best_val - self.tol else no_improvement + 1
                best_val = min(best_val, v)
        start = time.perf_counter()
        running_usage = _sum_usage(estimators)
        # Learners that take a ``max_circuit_executions`` parameter (Qascade's own) get a share of
        # the remaining budget for each stage, so the budget is a hard cap; others are only
        # checked between stages.
        budgeted = "max_circuit_executions" in template.get_params(deep=False)
        self._emit(f"{type(self).__name__}: fitting stages {n_old + 1}..{self.n_estimators}")

        def commit(n_keep: int, final_weights: list[FloatArray]) -> None:
            """Make the fitted attributes describe the first ``n_keep`` stages.

            The cost is linear in the number of stages (shallow list copies and small arrays);
            no array of the size of the data is copied.
            """
            self.estimators_ = estimators[:n_keep]
            self.estimator_features_ = features[:n_keep]
            self.estimator_weights_ = np.array(final_weights[:n_keep], dtype=np.float64).reshape(
                -1, k_out
            )
            self.estimator_weights_history_ = None if history is None else history[:n_keep]
            self.n_estimators_ = n_keep
            self.train_score_ = np.array(train_scores[:n_keep], dtype=np.float64)
            self.validation_score_ = np.array(val_scores[:n_keep]) if early else None
            self.oob_improvement_ = (
                np.array(oob[:n_keep], dtype=np.float64) if self.subsample < 1.0 else None
            )
            self._stage_reductions = np.array(reductions[:n_keep], dtype=np.float64)
            self._training_executions = spent_in_fit()
            self.n_circuit_executions_ = self._training_executions
            self.usage_ = (
                running_usage if n_keep == len(estimators) else _sum_usage(estimators[:n_keep])
            )

        for m in range(n_old, self.n_estimators):
            spent = spent_in_fit()
            if early and no_improvement >= cast(int, self.n_iter_no_change):
                break
            if self.max_circuit_executions is not None and spent >= self.max_circuit_executions:
                self._emit(
                    f"Stopping before stage {m + 1}: {spent} circuit executions used, "
                    f"budget {self.max_circuit_executions}."
                )
                break
            rng = self._stage_rng(m)
            if self.subsample < 1.0:
                n_in = max(1, int(self.subsample * n_tr))
                rows = np.sort(rng.choice(n_tr, n_in, replace=False))
            else:
                rows = all_rows
            feats = [
                all_features
                if n_sub == n_features
                else np.sort(rng.choice(n_features, n_sub, replace=False))
                for _ in range(n_learners)
            ]
            seeds = [int(rng.integers(_MAX_SEED)) for _ in range(n_learners)]

            neg_grad = loss.negative_gradient(y_tr, raw_tr, sw_tr)
            # Learners are trained on the in-bag rows with positive weight only: a zero-weight
            # row cannot change a weighted fit, and for circuit learners it would cost
            # circuit executions for nothing.
            fit_rows = rows[sw_tr[rows] > 0]

            learner_budget: int | None = None
            if self.max_circuit_executions is not None and budgeted:
                # Each learner of the stage may spend ``remaining // n_learners`` executions in
                # total: its fit (readout included, enforced by the learner) plus the predictions
                # the booster runs on it below, one execution per training row and per validation
                # row (times the measurement bases of a multi-output circuit). The prediction
                # cost is reserved; the rest is the learner's budget. A shared stage has one
                # learner, which takes it all.
                if shared:
                    prediction_cost = template.prediction_cost(n_tr + n_va)
                    fit_cost = template.prediction_cost(int(fit_rows.size))
                else:
                    prediction_cost = n_tr + n_va
                    fit_cost = int(fit_rows.size)
                share = (self.max_circuit_executions - spent) // n_learners
                minimum = fit_cost + prediction_cost
                if share < minimum:
                    self._emit(
                        f"Stopping before stage {m + 1}: the remaining budget "
                        f"{self.max_circuit_executions - spent} of "
                        f"{self.max_circuit_executions} circuit executions cannot pay for one "
                        f"stage ({n_learners} learner(s) needing {minimum} each: readout on "
                        f"{fit_rows.size} rows plus {prediction_cost} prediction rows)."
                    )
                    break
                learner_budget = share - prediction_cost
                own = template.get_params(deep=False)["max_circuit_executions"]
                if own is not None:
                    learner_budget = min(learner_budget, int(own))

            def fit_one(
                k: int,
                rows: IntArray = fit_rows,
                feats: list[IntArray] = feats,
                seeds: list[int] = seeds,
                neg_grad: FloatArray = neg_grad,
                learner_budget: int | None = learner_budget,
            ) -> tuple[Any, FloatArray, FloatArray]:
                learner = clone(template)
                if has_rs:
                    learner.set_params(random_state=seeds[k])
                if learner_budget is not None:
                    learner.set_params(max_circuit_executions=learner_budget)
                fit_params = {"sample_weight": sw_tr[rows]} if pass_sw else {}
                target = neg_grad[rows] if shared else neg_grad[rows, k]
                learner.fit(X_tr[np.ix_(rows, feats[k])], target, **fit_params)
                width = k_out if shared else None
                h_tr = _validated_prediction(learner, X_tr[:, feats[k]], width)
                if n_va:
                    h_va = _validated_prediction(learner, X_va[:, feats[k]], width)
                else:
                    h_va = np.zeros((0, k_out) if shared else 0)
                return learner, h_tr, h_va

            fitted = self._parallel(fit_one, list(range(n_learners)))
            if shared:
                h_tr, h_va = fitted[0][1], fitted[0][2]
            else:
                h_tr = np.column_stack([f[1] for f in fitted])
                h_va = np.column_stack([f[2] for f in fitted]) if n_va else np.zeros((0, k_out))

            if self.line_search:
                gamma = loss.line_search(y_tr[rows], raw_tr[rows], h_tr[rows], sw_tr[rows])
            else:
                gamma = np.ones(k_out)
            w_new = self.learning_rate * np.asarray(gamma, dtype=np.float64)

            loss_before = loss.loss(y_tr, raw_tr, sw_tr)
            oob_mask = np.ones(n_tr, dtype=bool)
            oob_mask[rows] = False
            oob_ok = self.subsample < 1.0 and bool(sw_tr[oob_mask].sum() > 0)
            oob_before = (
                loss.loss(y_tr[oob_mask], raw_tr[oob_mask], sw_tr[oob_mask]) if oob_ok else np.nan
            )

            raw_tr += h_tr * w_new
            reductions.append(loss_before - loss.loss(y_tr, raw_tr, sw_tr))
            estimators.append([f[0] for f in fitted])
            features.append(feats)
            weights.append(w_new)
            outputs_tr.append(h_tr)
            if early:
                outputs_va.append(h_va)
                raw_va += h_va * w_new
            if self.corrective:
                weights = self._corrective_weights(loss, y_tr, sw_tr, init, outputs_tr, weights)
                raw_tr = _accumulate(init, outputs_tr, weights, n_tr)
                raw_va = _accumulate(init, outputs_va, weights, n_va)
            if history is not None:
                history.append(np.array(weights))

            if self.subsample < 1.0:
                train_scores.append(loss.loss(y_tr[rows], raw_tr[rows], sw_tr[rows]))
            else:
                train_scores.append(loss.loss(y_tr, raw_tr, sw_tr))
            oob_after = (
                loss.loss(y_tr[oob_mask], raw_tr[oob_mask], sw_tr[oob_mask]) if oob_ok else np.nan
            )
            oob.append(oob_before - oob_after)

            for est in estimators[-1]:
                usage = getattr(est, "usage_", None)
                if usage is not None:
                    running_usage = usage.copy() if running_usage is None else running_usage + usage
            stop = False
            message = ""
            val: float | None = None
            if early:
                val = loss.loss(y_va, raw_va, sw_va)
                val_scores.append(val)
                message = f"  val loss {val:.6g}"
                if val < best_val - self.tol:
                    no_improvement = 0
                else:
                    no_improvement += 1
                best_val = min(best_val, val)
                stop = no_improvement >= cast(int, self.n_iter_no_change)
            if oob_ok:
                message += f"  oob improvement {oob[-1]:.4g}"
            elapsed = time.perf_counter() - start
            self._emit(
                f"stage {m + 1:4d}  train loss {train_scores[-1]:.6g}{message}  "
                f"circuit executions {spent_in_fit()}  time {elapsed:.2f}s"
            )
            commit(m + 1, weights)
            if monitor is not None:
                info = {
                    "stage": m + 1,
                    "train_loss": train_scores[-1],
                    "validation_loss": None if val is None else float(val),
                    "oob_improvement": float(oob[-1]) if oob_ok else None,
                    "n_circuit_executions": self._training_executions,
                    "elapsed_seconds": elapsed,
                }
                if monitor(m, self, info):
                    self._emit(f"Stopped by the monitor after stage {m + 1}.")
                    break
            if stop:
                self._emit(f"Early stopping: no improvement for {self.n_iter_no_change} stages.")
                break

        n_keep = len(estimators)
        if early and val_scores:
            n_keep = int(np.argmin(val_scores)) + 1
            if history is not None:
                weights = list(history[n_keep - 1])
        commit(n_keep, weights)
        # A zero budget deliberately asks for the initial estimate only; a positive one that
        # cannot pay for a stage is most likely a mistake.
        if n_keep == 0 and self.max_circuit_executions:
            warnings.warn(
                f"max_circuit_executions={self.max_circuit_executions} cannot pay for one stage, "
                "so the model has no stages and predicts the initial estimate. Raise the budget "
                "or use fewer rows.",
                UserWarning,
                stacklevel=3,
            )

    def _corrective_objective(
        self,
        w_flat: FloatArray,
        loss: BaseLoss,
        y: FloatArray,
        sw: FloatArray,
        init: FloatArray,
        stacked: FloatArray,
    ) -> tuple[float, FloatArray]:
        """Regularised training loss of the stage weights and its gradient."""
        n_stages, _, k_out = stacked.shape
        w = w_flat.reshape(n_stages, k_out)
        raw = init + np.einsum("jik,jk->ik", stacked, w)
        value = loss.loss(y, raw, sw) + self.corrective_l2 * float(np.sum(w * w))
        g = loss.gradient(y, raw) * (sw / sw.sum())[:, None]
        grad = np.einsum("ik,jik->jk", g, stacked) + 2.0 * self.corrective_l2 * w
        return value, np.asarray(grad, dtype=np.float64).ravel()

    def _corrective_weights(
        self,
        loss: BaseLoss,
        y: FloatArray,
        sw: FloatArray,
        init: FloatArray,
        outputs: Sequence[FloatArray],
        weights: Sequence[FloatArray],
    ) -> list[FloatArray]:
        """Jointly re-optimise all stage weights on the cached learner outputs.

        Minimises ``loss(y, init + sum_j outputs[j] * w[j]) + corrective_l2 * ||w||^2``:
        exactly by regularised least squares for :class:`~qascade.losses.SquaredError`,
        otherwise by L-BFGS-B started from the current weights. The result is kept only if its
        objective is not larger than that of the starting weights.
        """
        stacked = np.stack(outputs)
        w0 = np.array(weights, dtype=np.float64)
        n_stages, _, k_out = stacked.shape
        f0 = self._corrective_objective(w0.ravel(), loss, y, sw, init, stacked)[0]
        if isinstance(loss, SquaredError):
            root_w = np.sqrt(sw / sw.sum())
            design = np.vstack(
                [
                    stacked[:, :, 0].T * root_w[:, None],
                    np.sqrt(2.0 * self.corrective_l2) * np.eye(n_stages),
                ]
            )
            target = np.concatenate([(y - init[0]) * root_w, np.zeros(n_stages)])
            candidate = np.linalg.lstsq(design, target, rcond=None)[0].reshape(n_stages, 1)
        else:
            result = minimize(
                self._corrective_objective,
                w0.ravel(),
                args=(loss, y, sw, init, stacked),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 200},
            )
            candidate = np.asarray(result.x, dtype=np.float64).reshape(n_stages, k_out)
        if np.all(np.isfinite(candidate)):
            f1 = self._corrective_objective(candidate.ravel(), loss, y, sw, init, stacked)[0]
            if f1 <= f0:
                return list(candidate)
        return list(w0)

    # ------------------------------------------------------------------ prediction

    def _validate_x_predict(self, X: ArrayLike) -> FloatArray:
        check_is_fitted(self)
        return np.asarray(validate_data(self, X, reset=False, dtype=np.float64))

    def _raw_predict(self, X: ArrayLike) -> FloatArray:
        X_arr = self._validate_x_predict(X)
        outputs = self._stage_outputs(X_arr)
        return _accumulate(
            self.init_raw_prediction_, outputs, self.estimator_weights_, X_arr.shape[0]
        )

    def _staged_raw_predict(self, X: ArrayLike) -> Iterator[FloatArray]:
        X_arr = self._validate_x_predict(X)
        outputs = self._stage_outputs(X_arr)
        n = X_arr.shape[0]
        init = self.init_raw_prediction_
        history = self.estimator_weights_history_
        if history is None:
            raw = np.tile(init, (n, 1))
            for j, out in enumerate(outputs):
                raw += out * self.estimator_weights_[j]
                yield raw.copy()
        else:
            for m in range(len(outputs)):
                yield _accumulate(init, outputs[: m + 1], history[m], n)

    @property
    def feature_importances_(self) -> FloatArray:
        """Coarse impurity-free feature importances, shape ``(n_features_in_,)``.

        The training-loss reduction achieved by each stage's own step (before any corrective
        re-weighting; negative reductions count as zero) is split equally among the ``K``
        learners of the stage (one in ``multiclass="shared"`` mode) and then equally among the
        features each learner saw, summed
        over stages and normalised to sum to 1 (all zeros if no stage reduced the loss).

        This only says which features the stages that helped happened to see; it ignores how
        a learner used them. For a model-agnostic measure use
        :func:`sklearn.inspection.permutation_importance`.
        """
        check_is_fitted(self)
        importances = np.zeros(self.n_features_in_)
        for reduction, stage_features in zip(
            self._stage_reductions, self.estimator_features_, strict=True
        ):
            share = max(float(reduction), 0.0) / len(stage_features)
            for feats in stage_features:
                importances[feats] += share / len(feats)
        total = importances.sum()
        return importances / total if total > 0 else importances

    def attach(
        self,
        estimator: BaseEstimatorV2 | ExpectationEngine | None = None,
        pass_manager: PassManagerLike | None = None,
    ) -> Self:
        """Attach an execution backend to every fitted circuit learner, e.g. after loading.

        Pickling drops the learners' ``estimator`` and ``pass_manager`` (a backend connection
        cannot be saved). A model trained with a backend refuses to predict after loading
        until this method is called; ``attach()`` with no arguments selects the built-in
        exact simulator. Classical weak learners have no backend and are left alone.

        Parameters
        ----------
        estimator : None, qiskit.primitives.BaseEstimatorV2 or ExpectationEngine, default=None
            The backend, as for the ``estimator`` parameter of
            :class:`~qascade.learners.QNNRegressor`.
        pass_manager : object with a ``run(circuit)`` method, optional
            Transpilation for an Estimator primitive, as for the ``pass_manager`` parameter of
            :class:`~qascade.learners.QNNRegressor`.

        Returns
        -------
        self
            The booster, for chaining.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If the booster has not been fitted.

        Examples
        --------
        >>> import pickle
        >>> import numpy as np
        >>> from qascade.boosting import QNNBoostRegressor
        >>> from qascade.learners import QNNRegressor
        >>> X = np.linspace(0, 1, 20).reshape(-1, 1)
        >>> model = QNNBoostRegressor(
        ...     weak_learner=QNNRegressor(n_qubits=2, max_iter=3),
        ...     n_estimators=2,
        ...     random_state=0,
        ... ).fit(X, X[:, 0])
        >>> restored = pickle.loads(pickle.dumps(model)).attach()
        >>> bool(np.allclose(restored.predict(X), model.predict(X)))
        True
        """
        check_is_fitted(self)
        # New stages are clones of ``weak_learner``, so a warm-start fit needs it attached too.
        fitted = (learner for stage in self.estimators_ for learner in stage)
        for learner in (self.weak_learner, *fitted):
            attach = getattr(learner, "attach", None)
            if callable(attach):
                attach(estimator=estimator, pass_manager=pass_manager)
        return self

    def save(self, path: str | PathLike[str]) -> None:
        """Save the model with :func:`qascade.serialization.save_model`.

        Parameters
        ----------
        path : str or path-like
            Destination file. See :func:`qascade.serialization.save_model` for the format;
            the file contains a pickle and must only be loaded from a trusted source.
        """
        try:
            module = importlib.import_module("qascade.serialization")
            save_model = module.save_model
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                f"Saving needs qascade.serialization.save_model, which could not be imported "
                f"({exc}). The model can still be pickled or saved with joblib.dump."
            ) from exc
        save_model(self, path)


class QNNBoostRegressor(RegressorMixin, _BaseQNNBoost):
    """Gradient-boosted regressor whose weak learners are small circuits (or any regressor).

    Parameters
    ----------
    loss : str or BaseLoss, default="squared_error"
        Loss to minimise; see :mod:`qascade.losses`. One of ``"squared_error"`` (the half
        squared error, as in scikit-learn), ``"absolute_error"``, ``"huber"``, ``"quantile"``
        (the pinball loss at ``alpha=0.9``; use ``QuantileLoss(alpha=...)`` for other levels)
        or ``"poisson"`` (the half Poisson deviance with a log link: ``y`` must be
        non-negative with a positive sum, and ``predict`` returns ``exp`` of the boosted raw
        score, which is always positive).
    n_estimators : int, default=20
        Maximum number of boosting stages.
    learning_rate : float, default=0.3
        Shrinkage applied to every stage's step.
    subsample : float in (0, 1], default=1.0
        Fraction of training rows drawn without replacement for each stage.
    max_features : int, float, "sqrt" or None, default=None
        Features each weak learner sees, redrawn every stage. ``None``: all features, or the
        learner's ``feature_capacity`` if that is smaller. int: that many (an error if larger
        than the number of features or than ``feature_capacity``). float:
        ``max(1, int(max_features * n_features))``; ``"sqrt"``: ``max(1, int(sqrt(n_features)))``;
        both capped at ``feature_capacity``.
    weak_learner : regressor or None, default=None
        Any scikit-learn regressor, cloned for every stage. ``None`` uses
        ``qascade.learners.QNNRegressor()`` with its default settings. Configure the learner
        itself, for example ``weak_learner=QNNRegressor(n_qubits=6, max_iter=50)``; with
        :class:`~sklearn.model_selection.GridSearchCV` its settings are reached as
        ``weak_learner__n_qubits`` and so on.
    n_qubits : int, default="deprecated"
        Qubits of the default QCNN learner.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(n_qubits=...)``. Removed in 1.0.
    depth : int or None, default="deprecated"
        Number of QCNN levels (``None``: pool down to one qubit).

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(depth=...)``. Removed in 1.0.
    conv_reps : int, default="deprecated"
        Convolution layers per QCNN level.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(conv_reps=...)``. Removed in 1.0.
    share_weights : bool, default="deprecated"
        Share the parameters within each QCNN layer.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(share_weights=...)``. Removed in 1.0.
    feature_map : str or callable, default="deprecated"
        Feature map of the default learner.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(feature_map=...)``. Removed in 1.0.
    ansatz : str or callable, default="deprecated"
        Ansatz of the default learner.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(ansatz=...)``. Removed in 1.0.
    optimizer : str or optimizer, default="deprecated"
        Optimiser of the default learner.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(optimizer=...)``. Removed in 1.0.
    max_iter : int, default="deprecated"
        Training iterations of the default learner.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(max_iter=...)``. Removed in 1.0.
    estimator : BaseEstimatorV2 or None, default="deprecated"
        Qiskit Estimator primitive of the default learner (``None``: the built-in exact
        statevector engine). Never a scikit-learn estimator.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(estimator=...)``, or ``attach()`` after loading.
            Removed in 1.0.
    pass_manager : PassManager or None, default="deprecated"
        Transpiler pass manager of the default learner.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(pass_manager=...)``. Removed in 1.0.
    precision : float or None, default="deprecated"
        Target precision passed to the Estimator primitive.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(precision=...)``. Removed in 1.0.
    line_search : bool, default=True
        Choose each stage's step by minimising the loss along the learner's outputs on the
        in-bag rows; ``False`` uses step 1.
    corrective : bool, default=False
        After every stage re-optimise all stage weights jointly on the cached learner outputs
        (no circuit executions), minimising the training loss plus
        ``corrective_l2 * ||weights||**2``: exact for the squared error, L-BFGS-B otherwise;
        kept only if the objective does not increase.
    corrective_l2 : float, default=1e-6
        Ridge penalty of the corrective step.
    validation_fraction : float in (0, 1), default=0.1
        Fraction of the data held out for early stopping.
    n_iter_no_change : int or None, default=None
        Enables early stopping: stop once the validation loss has not improved on the best
        value so far by more than ``tol`` for this many consecutive stages, then truncate the
        model to the stage with the lowest validation loss.
    tol : float, default=1e-4
        Minimum validation-loss improvement for early stopping.
    max_circuit_executions : int or None, default=None
        Budget for the circuit executions spent inside ``fit`` calls (``n_circuit_executions_``,
        summed over warm-start continuations); calls to ``predict`` outside ``fit`` never count.
        With Qascade learners (those with a ``max_circuit_executions`` parameter) it is a hard
        cap: ``n_circuit_executions_`` never exceeds it. Before each stage the remaining budget
        is split evenly between the stage's learners; each learner keeps back the cost of the
        predictions the booster runs on the training rows (and the validation rows with early
        stopping) and gets the rest as its own budget, so it stops inside its optimisation when
        that is used up (a smaller ``max_circuit_executions`` on the weak learner wins). If the
        remaining budget cannot pay for a minimal stage (readout and predictions), the stage is
        not started. Other weak learners are only checked between stages, so the last stage can
        overshoot; learners without ``usage_`` count as zero.
    warm_start : bool, default=False
        Keep the fitted stages and add new ones on the next ``fit``.
    n_jobs : int or None, default=None
        Joblib threads for prediction over stages. Results do not depend on it.
    random_state : int, RandomState instance or None, default=None
        Seeds subsampling, the validation split and the learners (see Notes).
    verbose : int, default=0
        Print one progress line per stage when positive. The same messages always go to the
        ``qascade.boosting`` logger at INFO level, whatever ``verbose`` is; Qascade installs a
        ``NullHandler`` on the ``qascade`` logger, so configure ``logging`` to see them.

    Attributes
    ----------
    estimators_ : list of list of regressors
        ``n_estimators_`` stages of one fitted learner each.
    estimator_features_ : list of list of ndarray
        Feature indices each learner was trained on (and is evaluated on).
    estimator_weights_ : ndarray of shape (n_estimators_, 1)
        Final stage weights, including the learning rate.
    estimator_weights_history_ : list of ndarray or None
        With ``corrective=True``, element ``m`` holds the weights of stages ``0..m`` as they
        stood after stage ``m``; ``None`` otherwise.
    init_raw_prediction_ : ndarray of shape (1,)
        Constant initial prediction.
    train_score_ : ndarray of shape (n_estimators_,)
        Training loss after each stage (on the in-bag rows when ``subsample < 1``).
    validation_score_ : ndarray of shape (n_estimators_,) or None
        Validation loss after each stage when early stopping is enabled.
    oob_improvement_ : ndarray of shape (n_estimators_,) or None
        Loss decrease on the out-of-bag rows achieved by each stage when ``subsample < 1``
        (NaN when a stage had no out-of-bag weight); ``None`` otherwise.
    n_estimators_ : int
        Number of fitted stages.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Coarse loss-reduction importances (see the property's documentation).
    usage_ : object or None
        Sum of the learners' ``usage_`` resource counters as of the end of the last ``fit``,
        if they have one. Learners count executions made by ``predict`` too, so this includes
        predictions made before that ``fit`` and can exceed ``n_circuit_executions_``.
    n_circuit_executions_ : int
        Circuit executions spent inside ``fit`` calls, accumulated across ``warm_start``
        fits: learner training plus the predictions the booster makes while fitting. It
        excludes ``predict`` calls outside ``fit`` and is the quantity
        ``max_circuit_executions`` limits.
    loss_ : BaseLoss
        The fitted loss object.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Feature names seen during fit (only when ``X`` has string column names).

    See Also
    --------
    QNNBoostClassifier : The classification counterpart.
    sklearn.ensemble.GradientBoostingRegressor : Boosting of decision trees.

    Notes
    -----
    Every stage ``m`` draws its randomness (row subsample, feature subsets, learner seeds) from
    its own generator ``default_rng(SeedSequence(entropy, spawn_key=(0, m)))``, where
    ``entropy`` is fixed once per fresh fit from ``random_state``. Results are therefore
    independent of ``n_jobs``, and a warm-started continuation equals one longer fit.

    The learners' outputs on the training (and validation) rows are cached during fit, so the
    line search, the corrective step, the scores and early stopping never re-evaluate a
    learner.

    Examples
    --------
    The examples use a classical weak learner so that they run without quantum code; drop
    ``weak_learner`` to boost the default QCNN.

    >>> from sklearn.datasets import make_regression
    >>> from sklearn.tree import DecisionTreeRegressor
    >>> from qascade.boosting import QNNBoostRegressor
    >>> X, y = make_regression(n_samples=200, n_features=4, noise=1.0, random_state=0)
    >>> model = QNNBoostRegressor(
    ...     weak_learner=DecisionTreeRegressor(max_depth=3), n_estimators=30, random_state=0
    ... ).fit(X, y)
    >>> model.n_estimators_
    30
    >>> bool(model.score(X, y) > 0.9)
    True
    """

    def _make_loss(self) -> BaseLoss:
        loss = get_loss(self.loss, classification=False)
        if loss.n_outputs != 1:
            raise ValueError(
                f"QNNBoostRegressor needs a loss with one output column; {loss!r} has "
                f"{loss.n_outputs}."
            )
        return loss

    def predict(self, X: ArrayLike) -> FloatArray:
        """Predict regression targets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Returns
        -------
        ndarray of shape (n_samples,)

        Examples
        --------
        >>> from sklearn.datasets import make_regression
        >>> from sklearn.tree import DecisionTreeRegressor
        >>> from qascade.boosting import QNNBoostRegressor
        >>> X, y = make_regression(20, n_features=2, random_state=0)
        >>> model = QNNBoostRegressor(
        ...     weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=2
        ... ).fit(X, y)
        >>> model.predict(X[:3]).shape
        (3,)
        """
        raw = self._raw_predict(X)  # checks that the model is fitted before using loss_
        return self.loss_.inverse_link(raw)[:, 0]

    def staged_predict(self, X: ArrayLike) -> Iterator[FloatArray]:
        """Predict after each stage.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Yields
        ------
        ndarray of shape (n_samples,)
            Exactly ``n_estimators_`` arrays; the last equals :meth:`predict`.

        Examples
        --------
        >>> from sklearn.datasets import make_regression
        >>> from sklearn.tree import DecisionTreeRegressor
        >>> from qascade.boosting import QNNBoostRegressor
        >>> X, y = make_regression(20, n_features=2, random_state=0)
        >>> model = QNNBoostRegressor(
        ...     weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=2
        ... ).fit(X, y)
        >>> [p.shape for p in model.staged_predict(X[:3])]
        [(3,), (3,)]
        """
        for raw in self._staged_raw_predict(X):
            yield self.loss_.inverse_link(raw)[:, 0]


class QNNBoostClassifier(ClassifierMixin, _BaseQNNBoost):
    """Gradient-boosted classifier whose weak learners are small circuits (or any regressor).

    Binary problems boost the log-odds with :class:`~qascade.losses.LogLoss` (one learner per
    stage); problems with ``K > 2`` classes use :class:`~qascade.losses.MultinomialLoss` with
    one learner per class and stage, or, with ``multiclass="shared"``, one circuit per stage
    that is read out ``K`` times.

    Parameters
    ----------
    loss : "log_loss" or BaseLoss, default="log_loss"
        ``"log_loss"`` picks the binary or multinomial loss from the number of classes. A
        :class:`~qascade.losses.BaseLoss` instance must be a classification loss.
    class_weight : dict, "balanced" or None, default=None
        Weights associated with the classes, as in scikit-learn
        (:func:`sklearn.utils.class_weight.compute_sample_weight`): ``None`` gives every class
        weight 1, ``"balanced"`` uses ``n_samples / (n_classes * bincount(y))`` and a dict maps
        class labels to weights. They are computed from the labels of ``y`` and multiplied into
        ``sample_weight`` before anything else, so they enter the initial prediction, the weak
        learner fits, the line search, the training loss and the early-stopping validation
        loss of the internal split, as in ``HistGradientBoostingClassifier``. They are not
        applied to a validation set passed to ``fit``.
    multiclass : "independent" or "shared", default="independent"
        How a problem with ``K > 2`` classes is fitted (binary problems ignore it).
        ``"independent"`` fits ``K`` learners per stage, one per column of the multinomial
        negative gradient. ``"shared"`` fits *one* circuit per stage with a single set of
        weights, read out by ``K`` single-``Z`` observables on ``K`` distinct qubits; one
        measurement basis gives all ``K`` values, so a stage costs about ``1/K`` of the circuit
        executions of ``"independent"`` (see ``n_circuit_executions_``). Its accuracy can be
        lower than ``"independent"``, slightly on easy problems and clearly on harder ones: it
        is a cost option, not an accuracy gain. It needs ``weak_learner=None`` or a
        :class:`~qascade.learners.QNNRegressor` whose circuit has at least ``K`` readout qubits
        (with the default QCNN, which reads out one qubit, it does not; use
        ``QNNRegressor(ansatz="hardware_efficient")``, which reads out every qubit, with
        ``n_qubits >= K``); anything else raises a ``ValueError`` at ``fit``. A stage then has
        one learner, so ``n_jobs`` has nothing to parallelise within it, ``estimators_[j]``
        holds that single multi-output learner and ``estimator_features_[j]`` its one feature
        subset; the learners' ``max_circuit_executions`` share is the whole remaining budget
        rather than ``1/K`` of it. With ``warm_start=True`` the setting must not change between
        fits.
    n_estimators : int, default=20
        Maximum number of boosting stages.
    learning_rate : float, default=0.3
        Shrinkage applied to every stage's step.
    subsample : float in (0, 1], default=1.0
        Fraction of training rows drawn without replacement for each stage (shared by the
        learners of a stage).
    max_features : int, float, "sqrt" or None, default=None
        Features each weak learner sees, redrawn every stage and for every class. ``None``:
        all features, or the learner's ``feature_capacity`` if that is smaller. int: that many
        (an error if larger than the number of features or than ``feature_capacity``). float:
        ``max(1, int(max_features * n_features))``; ``"sqrt"``:
        ``max(1, int(sqrt(n_features)))``; both capped at ``feature_capacity``.
    weak_learner : regressor or None, default=None
        Any scikit-learn *regressor* (it is fitted to pseudo-residuals), cloned for every
        stage and class. ``None`` uses ``qascade.learners.QNNRegressor()`` with its default
        settings. Configure the learner itself, for example
        ``weak_learner=QNNRegressor(n_qubits=6, max_iter=50)``; with
        :class:`~sklearn.model_selection.GridSearchCV` its settings are reached as
        ``weak_learner__n_qubits`` and so on.
    n_qubits : int, default="deprecated"
        Qubits of the default QCNN learner.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(n_qubits=...)``. Removed in 1.0.
    depth : int or None, default="deprecated"
        Number of QCNN levels (``None``: pool down to one qubit).

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(depth=...)``. Removed in 1.0.
    conv_reps : int, default="deprecated"
        Convolution layers per QCNN level.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(conv_reps=...)``. Removed in 1.0.
    share_weights : bool, default="deprecated"
        Share the parameters within each QCNN layer.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(share_weights=...)``. Removed in 1.0.
    feature_map : str or callable, default="deprecated"
        Feature map of the default learner.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(feature_map=...)``. Removed in 1.0.
    ansatz : str or callable, default="deprecated"
        Ansatz of the default learner.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(ansatz=...)``. Removed in 1.0.
    optimizer : str or optimizer, default="deprecated"
        Optimiser of the default learner.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(optimizer=...)``. Removed in 1.0.
    max_iter : int, default="deprecated"
        Training iterations of the default learner.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(max_iter=...)``. Removed in 1.0.
    estimator : BaseEstimatorV2 or None, default="deprecated"
        Qiskit Estimator primitive of the default learner (``None``: the built-in exact
        statevector engine). Never a scikit-learn estimator.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(estimator=...)``, or ``attach()`` after loading.
            Removed in 1.0.
    pass_manager : PassManager or None, default="deprecated"
        Transpiler pass manager of the default learner.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(pass_manager=...)``. Removed in 1.0.
    precision : float or None, default="deprecated"
        Target precision passed to the Estimator primitive.

        .. deprecated:: 0.2
            Use ``weak_learner=QNNRegressor(precision=...)``. Removed in 1.0.
    line_search : bool, default=True
        Choose each stage's steps by minimising the loss along the learners' outputs on the
        in-bag rows (one coordinate sweep over the classes for the multinomial loss);
        ``False`` uses step 1.
    corrective : bool, default=False
        After every stage re-optimise all stage weights jointly on the cached learner outputs
        with L-BFGS-B (no circuit executions), minimising the training loss plus
        ``corrective_l2 * ||weights||**2``; kept only if the objective does not increase.
    corrective_l2 : float, default=1e-6
        Ridge penalty of the corrective step.
    validation_fraction : float in (0, 1), default=0.1
        Fraction of the data held out (stratified) for early stopping.
    n_iter_no_change : int or None, default=None
        Enables early stopping: stop once the validation loss has not improved on the best
        value so far by more than ``tol`` for this many consecutive stages, then truncate the
        model to the stage with the lowest validation loss.
    tol : float, default=1e-4
        Minimum validation-loss improvement for early stopping.
    max_circuit_executions : int or None, default=None
        Budget for the circuit executions spent inside ``fit`` calls (``n_circuit_executions_``,
        summed over warm-start continuations); calls to ``predict`` outside ``fit`` never count.
        With Qascade learners (those with a ``max_circuit_executions`` parameter) it is a hard
        cap: ``n_circuit_executions_`` never exceeds it. Before each stage the remaining budget
        is split evenly between the stage's learners; each learner keeps back the cost of the
        predictions the booster runs on the training rows (and the validation rows with early
        stopping) and gets the rest as its own budget, so it stops inside its optimisation when
        that is used up (a smaller ``max_circuit_executions`` on the weak learner wins). If the
        remaining budget cannot pay for a minimal stage (readout and predictions), the stage is
        not started. Other weak learners are only checked between stages, so the last stage can
        overshoot; learners without ``usage_`` count as zero.
    warm_start : bool, default=False
        Keep the fitted stages and add new ones on the next ``fit``.
    n_jobs : int or None, default=None
        Joblib threads for the ``K`` learners of a stage and for prediction over stages.
        Results do not depend on it.
    random_state : int, RandomState instance or None, default=None
        Seeds subsampling, the validation split and the learners (see Notes).
    verbose : int, default=0
        Print one progress line per stage when positive. The same messages always go to the
        ``qascade.boosting`` logger at INFO level, whatever ``verbose`` is; Qascade installs a
        ``NullHandler`` on the ``qascade`` logger, so configure ``logging`` to see them.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels.
    estimators_ : list of list of regressors
        ``n_estimators_`` stages of ``K`` fitted learners (``K = 1`` for binary problems); one
        multi-output learner per stage with ``multiclass="shared"``.
    estimator_features_ : list of list of ndarray
        Feature indices each learner was trained on (and is evaluated on).
    estimator_weights_ : ndarray of shape (n_estimators_, K)
        Final stage weights, including the learning rate.
    estimator_weights_history_ : list of ndarray or None
        With ``corrective=True``, element ``m`` holds the weights of stages ``0..m`` as they
        stood after stage ``m``; ``None`` otherwise.
    init_raw_prediction_ : ndarray of shape (K,)
        Initial log-odds (binary) or log-priors (multiclass).
    train_score_ : ndarray of shape (n_estimators_,)
        Training loss after each stage (on the in-bag rows when ``subsample < 1``).
    validation_score_ : ndarray of shape (n_estimators_,) or None
        Validation loss after each stage when early stopping is enabled.
    oob_improvement_ : ndarray of shape (n_estimators_,) or None
        Out-of-bag loss decrease of each stage when ``subsample < 1``; ``None`` otherwise.
    n_estimators_ : int
        Number of fitted stages.
    feature_importances_ : ndarray of shape (n_features_in_,)
        Coarse loss-reduction importances (see the property's documentation).
    usage_ : object or None
        Sum of the learners' ``usage_`` resource counters as of the end of the last ``fit``,
        if they have one. Learners count executions made by ``predict`` too, so this includes
        predictions made before that ``fit`` and can exceed ``n_circuit_executions_``.
    n_circuit_executions_ : int
        Circuit executions spent inside ``fit`` calls, accumulated across ``warm_start``
        fits: learner training plus the predictions the booster makes while fitting. It
        excludes ``predict`` calls outside ``fit`` and is the quantity
        ``max_circuit_executions`` limits.
    loss_ : BaseLoss
        The fitted loss object.
    n_features_in_ : int
        Number of features seen during fit.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Feature names seen during fit (only when ``X`` has string column names).

    See Also
    --------
    QNNBoostRegressor : The regression counterpart.
    sklearn.ensemble.GradientBoostingClassifier : Boosting of decision trees.

    Notes
    -----
    Seeding, caching and early stopping work as described for
    :class:`QNNBoostRegressor`. Unlike scikit-learn's ``GradientBoostingClassifier``, the
    step of a stage is found by a line search along the learner's outputs, not by Newton
    updates of tree leaves, so results differ from it even with tree learners.

    Examples
    --------
    The example uses a classical weak learner so that it runs without quantum code; drop
    ``weak_learner`` to boost the default QCNN.

    >>> from sklearn.datasets import make_moons
    >>> from sklearn.tree import DecisionTreeRegressor
    >>> from qascade.boosting import QNNBoostClassifier
    >>> X, y = make_moons(200, noise=0.2, random_state=0)
    >>> clf = QNNBoostClassifier(
    ...     weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=20, random_state=0
    ... ).fit(X, y)
    >>> clf.predict_proba(X[:2]).shape
    (2, 2)
    >>> bool(clf.score(X, y) > 0.9)
    True
    """

    _classification = True
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        **_COMMON_CONSTRAINTS,
        "loss": [StrOptions({"log_loss"}), BaseLoss],
        "class_weight": [dict, StrOptions({"balanced"}), None],
        "multiclass": [StrOptions({"independent", "shared"})],
    }

    def __init__(
        self,
        *,
        loss: str | BaseLoss = "log_loss",
        class_weight: dict[Any, float] | str | None = None,
        multiclass: str = "independent",
        n_estimators: int = 20,
        learning_rate: float = 0.3,
        subsample: float = 1.0,
        max_features: int | float | str | None = None,
        weak_learner: WeakLearnerLike | None = None,
        n_qubits: int | str = _DEPRECATED,
        depth: int | str = _DEPRECATED,
        conv_reps: int | str = _DEPRECATED,
        share_weights: bool | str = _DEPRECATED,
        feature_map: str | Callable[..., Any] = _DEPRECATED,
        ansatz: str | Callable[..., Any] = _DEPRECATED,
        optimizer: str | BaseOptimizer = _DEPRECATED,
        max_iter: int | str = _DEPRECATED,
        estimator: BaseEstimatorV2 | ExpectationEngine | str | None = _DEPRECATED,
        pass_manager: PassManagerLike | str | None = _DEPRECATED,
        precision: float | str | None = _DEPRECATED,
        line_search: bool = True,
        corrective: bool = False,
        corrective_l2: float = 1e-6,
        validation_fraction: float = 0.1,
        n_iter_no_change: int | None = None,
        tol: float = 1e-4,
        max_circuit_executions: int | None = None,
        warm_start: bool = False,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            loss=loss,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            subsample=subsample,
            max_features=max_features,
            weak_learner=weak_learner,
            n_qubits=n_qubits,
            depth=depth,
            conv_reps=conv_reps,
            share_weights=share_weights,
            feature_map=feature_map,
            ansatz=ansatz,
            optimizer=optimizer,
            max_iter=max_iter,
            estimator=estimator,
            pass_manager=pass_manager,
            precision=precision,
            line_search=line_search,
            corrective=corrective,
            corrective_l2=corrective_l2,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
            max_circuit_executions=max_circuit_executions,
            warm_start=warm_start,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
        )
        self.class_weight = class_weight
        self.multiclass = multiclass

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Models saved before ``class_weight`` or ``multiclass`` existed get their defaults, so
        # that ``get_params`` and ``clone`` work on them.
        super().__setstate__({"class_weight": None, "multiclass": "independent", **state})

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = True
        tags.classifier_tags.multi_label = False
        return tags

    def _encode_targets(self, y: NDArray[Any], sample_weight: FloatArray, warm: bool) -> FloatArray:
        check_classification_targets(y)
        classes, encoded = np.unique(y, return_inverse=True)
        if warm and not np.array_equal(classes, self.classes_):
            raise ValueError(
                f"warm_start=True needs the same classes as the previous fit "
                f"({self.classes_.tolist()}); got {classes.tolist()}."
            )
        positive = np.bincount(encoded, weights=sample_weight, minlength=classes.size) > 0
        n_positive = int(positive.sum())
        if n_positive < 2:
            raise ValueError(
                f"y contains {n_positive} class with positive sample weight; "
                f"{type(self).__name__} needs samples of at least 2 classes."
            )
        self.classes_ = classes
        return encoded.astype(np.float64)

    def _make_loss(self) -> BaseLoss:
        return get_loss(self.loss, classification=True, n_classes=int(self.classes_.size))

    def _apply_class_weight(self, y: NDArray[Any], sample_weight: FloatArray) -> FloatArray:
        if self.class_weight is None:
            return sample_weight
        weights = compute_sample_weight(self.class_weight, y)
        return np.asarray(sample_weight * weights, dtype=np.float64)

    def _encode_val_targets(self, y: NDArray[Any]) -> FloatArray:
        check_classification_targets(y)
        unseen = np.setdiff1d(np.unique(y), self.classes_)
        if unseen.size:
            raise ValueError(
                f"y_val contains labels {unseen.tolist()} that are not among the classes of the "
                f"training data ({self.classes_.tolist()})."
            )
        return np.searchsorted(self.classes_, y).astype(np.float64)

    def _labels_from_proba(self, proba: FloatArray) -> NDArray[Any]:
        return np.asarray(self.classes_[np.argmax(proba, axis=1)])

    @staticmethod
    def _decision(raw: FloatArray) -> FloatArray:
        return raw[:, 0] if raw.shape[1] == 1 else raw

    def decision_function(self, X: ArrayLike) -> FloatArray:
        """Raw scores: log-odds of ``classes_[1]`` (binary) or per-class scores.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Returns
        -------
        ndarray of shape (n_samples,) or (n_samples, n_classes)

        Examples
        --------
        >>> from sklearn.datasets import make_moons
        >>> from sklearn.tree import DecisionTreeRegressor
        >>> from qascade.boosting import QNNBoostClassifier
        >>> X, y = make_moons(40, noise=0.2, random_state=0)
        >>> clf = QNNBoostClassifier(
        ...     weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=2
        ... ).fit(X, y)
        >>> clf.decision_function(X[:3]).shape
        (3,)
        """
        return self._decision(self._raw_predict(X))

    def staged_decision_function(self, X: ArrayLike) -> Iterator[FloatArray]:
        """Raw scores after each stage.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Yields
        ------
        ndarray of shape (n_samples,) or (n_samples, n_classes)
            Exactly ``n_estimators_`` arrays.

        Examples
        --------
        >>> from sklearn.datasets import make_moons
        >>> from sklearn.tree import DecisionTreeRegressor
        >>> from qascade.boosting import QNNBoostClassifier
        >>> X, y = make_moons(40, noise=0.2, random_state=0)
        >>> clf = QNNBoostClassifier(
        ...     weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=2
        ... ).fit(X, y)
        >>> len(list(clf.staged_decision_function(X[:3])))
        2
        """
        for raw in self._staged_raw_predict(X):
            yield self._decision(raw)

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """Class probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Columns follow ``classes_``.

        Examples
        --------
        >>> from sklearn.datasets import make_moons
        >>> from sklearn.tree import DecisionTreeRegressor
        >>> from qascade.boosting import QNNBoostClassifier
        >>> X, y = make_moons(40, noise=0.2, random_state=0)
        >>> clf = QNNBoostClassifier(
        ...     weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=2
        ... ).fit(X, y)
        >>> clf.predict_proba(X[:3]).shape
        (3, 2)
        """
        raw = self._raw_predict(X)  # checks that the model is fitted before using loss_
        return self.loss_.predict_proba(raw)

    def predict_log_proba(self, X: ArrayLike) -> FloatArray:
        """Logarithm of the class probabilities, computed stably.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)

        Examples
        --------
        >>> from sklearn.datasets import make_moons
        >>> from sklearn.tree import DecisionTreeRegressor
        >>> from qascade.boosting import QNNBoostClassifier
        >>> X, y = make_moons(40, noise=0.2, random_state=0)
        >>> clf = QNNBoostClassifier(
        ...     weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=2
        ... ).fit(X, y)
        >>> bool((clf.predict_log_proba(X[:3]) <= 0).all())
        True
        """
        raw = self._raw_predict(X)
        return self.loss_.predict_log_proba(raw)

    def staged_predict_proba(self, X: ArrayLike) -> Iterator[FloatArray]:
        """Class probabilities after each stage.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Yields
        ------
        ndarray of shape (n_samples, n_classes)
            Exactly ``n_estimators_`` arrays.

        Examples
        --------
        >>> from sklearn.datasets import make_moons
        >>> from sklearn.tree import DecisionTreeRegressor
        >>> from qascade.boosting import QNNBoostClassifier
        >>> X, y = make_moons(40, noise=0.2, random_state=0)
        >>> clf = QNNBoostClassifier(
        ...     weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=2
        ... ).fit(X, y)
        >>> [p.shape for p in clf.staged_predict_proba(X[:3])]
        [(3, 2), (3, 2)]
        """
        for raw in self._staged_raw_predict(X):
            yield self.loss_.predict_proba(raw)

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        """Predict class labels (the most probable class).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Returns
        -------
        ndarray of shape (n_samples,)

        Examples
        --------
        >>> from sklearn.datasets import make_moons
        >>> from sklearn.tree import DecisionTreeRegressor
        >>> from qascade.boosting import QNNBoostClassifier
        >>> X, y = make_moons(40, noise=0.2, random_state=0)
        >>> clf = QNNBoostClassifier(
        ...     weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=2
        ... ).fit(X, y)
        >>> clf.predict(X[:3]).shape
        (3,)
        """
        return self._labels_from_proba(self.predict_proba(X))

    def staged_predict(self, X: ArrayLike) -> Iterator[NDArray[Any]]:
        """Predict class labels after each stage.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Yields
        ------
        ndarray of shape (n_samples,)
            Exactly ``n_estimators_`` arrays; the last equals :meth:`predict`.

        Examples
        --------
        >>> from sklearn.datasets import make_moons
        >>> from sklearn.tree import DecisionTreeRegressor
        >>> from qascade.boosting import QNNBoostClassifier
        >>> X, y = make_moons(40, noise=0.2, random_state=0)
        >>> clf = QNNBoostClassifier(
        ...     weak_learner=DecisionTreeRegressor(max_depth=2), n_estimators=2
        ... ).fit(X, y)
        >>> len(list(clf.staged_predict(X[:3])))
        2
        """
        for proba in self.staged_predict_proba(X):
            yield self._labels_from_proba(proba)
