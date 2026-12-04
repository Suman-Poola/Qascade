# mypy: allow-subclassing-any
"""Scikit-learn regressors whose model is a parameterised quantum circuit.

:class:`CircuitRegressor` wraps any circuit with feature and weight parameters;
:class:`QNNRegressor` builds a feature map and a quantum convolutional neural network (QCNN)
from a few options. Both are ordinary scikit-learn regressors and serve as the default weak
learners of :mod:`qascade.boosting`.

Training
--------
For training rows ``x_i`` with targets ``y_i`` and weights ``s_i`` (rows with ``s_i = 0`` are
dropped before anything else, so they cost no circuit executions):

1. **Inputs.** With ``input_scaling="minmax"`` each feature is mapped affinely to ``[0, pi]``
   using its minimum and maximum over the training rows (a constant feature maps to 0); the
   scaled values are the feature-parameter angles. ``None`` uses the raw values as angles. A
   feature map with derived parameters (``"zz"``, ``"iqp"``) then turns the angles into its
   parameter values (products of angles) with the ``metadata["feature_transform"]`` of its
   circuit, identically in ``fit`` and ``predict``.
2. **Target.** ``t_i = (y_i - mu) / scale`` with ``mu`` the weighted mean of ``y`` and
   ``scale = max_i |y_i - mu|`` (1 if that is 0), so ``t`` lies in ``[-1, 1]`` like an
   expectation value.
3. **Weights.** The circuit weights ``w`` minimise the weighted mean squared error
   ``sum_i s_i (<O>(x_i, w) - t_i)**2 / sum_i s_i`` with the chosen optimiser, on mini-batches
   when ``batch_size`` is set. Gradient-based optimisers receive exact gradients from the engine
   (adjoint method or parameter shift).
4. **Readout.** With the trained weights, an affine readout ``a * <O> + b`` is fitted to ``y``
   by weighted least squares (closed form). ``predict`` returns ``a * <O>(x, w) + b``.

Backends
--------
``estimator=None`` uses the built-in exact :class:`~qascade.execution.StatevectorEngine`; a
Qiskit ``BaseEstimatorV2`` (reference, Aer, IBM Runtime, ...) is wrapped in a
:class:`~qascade.execution.PrimitiveEngine`; an :class:`~qascade.execution.ExpectationEngine`
is used as is. :func:`sklearn.base.clone` and :func:`copy.deepcopy` share ``estimator`` and
``pass_manager`` by reference (a backend connection is a shared resource); pickling drops them,
and :meth:`CircuitRegressor.attach` re-attaches a backend after loading.

Resource accounting
-------------------
``usage_`` counts every expectation value and gradient the fitted learner has requested, in
hardware-equivalent circuit executions (see :class:`~qascade.execution.ResourceUsage`). It
covers training, the readout fit and every later call of ``predict``, because on hardware each
of those runs circuits.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Iterable, Sequence
from numbers import Integral, Real
from typing import Any, ClassVar, Self, TypeAlias, TypeVar, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from qiskit import qasm3
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.primitives import BaseEstimatorV2
from qiskit.quantum_info import SparsePauliOp
from sklearn.base import BaseEstimator, RegressorMixin, _fit_context, clone
from sklearn.utils._param_validation import Hidden, Interval, StrOptions
from sklearn.utils.validation import (
    _check_sample_weight,
    check_is_fitted,
    check_random_state,
    validate_data,
)

from qascade._typing import PassManagerLike
from qascade.circuits import (
    _compose_with_reuploading,
    angle_feature_map,
    get_ansatz,
    get_feature_map,
    hardware_efficient_ansatz,
    iqp_feature_map,
    qcnn_ansatz,
    zz_feature_map,
)
from qascade.exceptions import NotSupportedError, QascadeError
from qascade.execution import CompiledCircuit, ExpectationEngine, ResourceUsage, resolve_engine
from qascade.execution._analysis import analyze_circuit
from qascade.execution._base import _USAGE_LOCK
from qascade.optimizers import BaseOptimizer, SequentialMinimizer, get_optimizer

__all__ = ["CircuitRegressor", "QNNRegressor"]

_F = TypeVar("_F", bound=Callable[..., Any])

#: One observable, or a list of them for a circuit with several outputs.
_Observables: TypeAlias = SparsePauliOp | list[SparsePauliOp]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]

#: Exclusive upper bound of the integer seed drawn from ``random_state`` for the optimiser and
#: the mini-batches.
_MAX_SEED = 2**31 - 1

#: Readout outputs whose weighted variance is at most this are treated as constant: the readout
#: slope is then 0 and the intercept is the weighted mean of ``y``.
_MIN_OUTPUT_VARIANCE = 1e-12

#: Parameters shared by reference by ``clone``/``deepcopy`` and dropped by pickling.
_BACKEND_PARAMS = ("estimator", "pass_manager")

_TRAINING_CONSTRAINTS: dict[str, Any] = {
    "input_scaling": [None, StrOptions({"minmax"})],
    "clip_inputs": ["boolean"],
    "optimizer": [str, BaseOptimizer],
    "max_iter": [Interval(Integral, 0, None, closed="left")],
    "learning_rate_init": [None, Interval(Real, 0.0, None, closed="neither")],
    "learning_rate": [
        Hidden(StrOptions({"deprecated"})),
        Interval(Real, 0.0, None, closed="neither"),
    ],
    "batch_size": [None, Interval(Integral, 1, None, closed="left")],
    "initial_weights": [None, "array-like"],
    "estimator": "no_validation",
    "pass_manager": "no_validation",
    "precision": [None, Interval(Real, 0.0, None, closed="left")],
    "max_circuit_executions": [None, Interval(Integral, 0, None, closed="left")],
    "random_state": ["random_state"],
}


class _BudgetExhaustedError(Exception):
    """Raised inside the objective when the next evaluation would exceed the budget (private)."""


def _fit_context_typed(func: _F) -> _F:
    """Typed wrapper of scikit-learn's (untyped) ``_fit_context`` decorator."""
    return cast(_F, _fit_context(prefer_skip_nested_validation=True)(func))


def _check_parameters(value: object, name: str) -> tuple[Parameter, ...]:
    """Return ``value`` as a tuple of distinct Qiskit parameters."""
    if isinstance(value, (str, bytes, Parameter)):
        raise TypeError(
            f"{name} must be a sequence of qiskit.circuit.Parameter (e.g. a ParameterVector); "
            f"got {type(value).__name__}."
        )
    try:
        items: tuple[Any, ...] = tuple(cast(Iterable[Any], value))
    except TypeError as exc:
        raise TypeError(
            f"{name} must be a sequence of qiskit.circuit.Parameter (e.g. a ParameterVector); "
            f"got {type(value).__name__}."
        ) from exc
    for item in items:
        if not isinstance(item, Parameter):
            raise TypeError(
                f"{name} must contain qiskit.circuit.Parameter objects only; got "
                f"{type(item).__name__} {item!r}."
            )
    if len(set(items)) != len(items):
        raise ValueError(f"{name} contains repeated parameters.")
    return items


def _default_observable(circuit: Any) -> SparsePauliOp:
    """Mean ``Z`` on ``metadata["readout_qubits"]`` if present, else on every qubit."""
    n_qubits = int(circuit.num_qubits)
    metadata = circuit.metadata or {}
    qubits = list(metadata.get("readout_qubits", range(n_qubits)))
    weight = 1.0 / len(qubits)
    return SparsePauliOp.from_sparse_list([("Z", [q], weight) for q in qubits], n_qubits)


class _WeightedMSE:
    """Weighted mean squared error between circuit outputs and targets, as a function of weights.

    Holds the feature angles of the training rows and evaluates the loss (and its gradient with
    respect to the weight columns) on the current mini-batch. :meth:`resample` draws the next
    mini-batch; the learner calls it once per optimiser iteration, so the values an optimiser
    compares within one iteration (for example SPSA's two perturbed points) use the same rows.

    Parameters
    ----------
    compiled : CompiledCircuit
        Compiled circuit whose columns are the feature parameters followed by the weights.
    angles : ndarray of shape (n, n_feature_parameters)
        Feature-parameter values of the training rows.
    target : ndarray of shape (n,) or (n, K)
        Standardised targets; with ``K`` columns the loss is the sum over the columns and the
        compiled circuit must have ``K`` outputs.
    sample_weight : ndarray of shape (n,)
        Positive row weights.
    batch_size : int or None
        Rows per mini-batch; ``None`` (or at least ``n``) uses every row.
    rng : numpy.random.Generator
        Source of the mini-batches.
    """

    def __init__(
        self,
        compiled: CompiledCircuit,
        angles: FloatArray,
        target: FloatArray,
        sample_weight: FloatArray,
        batch_size: int | None,
        rng: np.random.Generator,
    ) -> None:
        self.compiled = compiled
        self.angles = angles
        self.target = target
        self.sample_weight = sample_weight
        n = angles.shape[0]
        self.batch_size = None if batch_size is None or batch_size >= n else int(batch_size)
        self.rng = rng
        self.n_features = angles.shape[1]
        self.wrt = list(range(self.n_features, compiled.num_parameters))
        self.rows: IntArray = np.arange(n)
        self.resample()

    def resample(self) -> None:
        """Draw the rows of the next mini-batch (a no-op for full-batch training)."""
        if self.batch_size is not None:
            n = self.angles.shape[0]
            self.rows = np.sort(self.rng.choice(n, self.batch_size, replace=False))

    def _values(self, weights: FloatArray) -> FloatArray:
        rows = self.rows
        values = np.empty((rows.size, self.compiled.num_parameters), dtype=np.float64)
        values[:, : self.n_features] = self.angles[rows]
        values[:, self.n_features :] = weights
        return values

    def value(self, weights: FloatArray) -> float:
        """Return the loss on the current mini-batch."""
        out = self.compiled.expectation(self._values(weights))
        sw = self.sample_weight[self.rows]
        residual = out - self.target[self.rows]
        if residual.ndim == 2:  # several outputs: the sum over outputs of the weighted MSE
            return float(np.sum(sw[:, None] * residual * residual) / sw.sum())
        return float(np.dot(sw, residual * residual) / sw.sum())

    def value_and_gradient(self, weights: FloatArray) -> tuple[float, FloatArray]:
        """Return the loss on the current mini-batch and its gradient in the weights."""
        sw = self.sample_weight[self.rows]
        target = self.target[self.rows]
        total = sw.sum()
        factor = sw[:, None] if target.ndim == 2 else sw
        out, gradient = self.compiled.value_and_weighted_gradient(
            self._values(weights), self.wrt, lambda out: (2.0 / total) * factor * (out - target)
        )
        residual = out - target
        if residual.ndim == 2:
            value = float(np.sum(factor * residual * residual) / total)
        else:
            value = float(np.dot(sw, residual * residual) / total)
        return value, np.asarray(gradient, dtype=np.float64)


def _weight_frequency(circuit: Any, parameters: tuple[Any, ...], n_features: int) -> int:
    """Degree ``K`` of the squared-error loss as a trigonometric polynomial in any one weight.

    A Pauli rotation ``exp(-i theta P / 2)`` with ``theta = a w + b`` makes an expectation value
    a trigonometric polynomial of degree ``|a|`` in ``w``; a weight that enters several
    rotations adds the degrees, and squaring doubles it. The rotations come from the engines'
    own circuit analysis.

    Raises
    ------
    ValueError
        If a weight enters a gate that is not such a rotation, or a slope is not an integer.
    """
    analysis = analyze_circuit(circuit, parameters)
    weights = set(parameters[n_features:])
    advice = (
        'Pass an explicit integer, for example SequentialMinimizer(frequency=4); frequency="auto" '
        "needs every weight to enter only Pauli rotations with an integer slope, because the "
        "loss is then a trigonometric polynomial of known degree in each weight."
    )
    for info in analysis.instructions:
        if info.has_parameters and info.kind != "rotation":
            used = {
                p
                for param in circuit.data[info.position].operation.params
                for p in getattr(param, "parameters", ())
            }
            if used & weights:
                raise ValueError(
                    f"optimizer='sequential' cannot infer its frequency: the instruction "
                    f"{info.name!r} depends on a weight but is not a Pauli rotation with an "
                    f"angle affine in one parameter. {advice}"
                )
    degree = np.zeros(len(parameters))
    for rotation in analysis.rotations:
        if rotation.parameter_index < n_features:
            continue
        slope = abs(rotation.coefficient)
        if abs(slope - round(slope)) > 1e-9:
            raise ValueError(
                f"optimizer='sequential' cannot infer its frequency: gate {rotation.name!r} has "
                f"the non-integer slope {rotation.coefficient} in a weight. {advice}"
            )
        degree[rotation.parameter_index] += round(slope)
    return 2 * max(1, int(np.max(degree, initial=0.0)))


class _BaseCircuitRegressor(RegressorMixin, BaseEstimator):
    """Training, prediction and backend handling shared by the circuit regressors (private).

    Subclasses define ``__init__`` (parameters only) and :meth:`_build`, which returns the
    circuit, its feature and weight parameters and the observable for a given number of
    features.
    """

    # Fitted attributes, declared for the type checker only.
    weights_: FloatArray
    readout_: tuple[float, float]
    n_iter_: int
    loss_curve_: list[float]
    budget_exhausted_: bool
    usage_: ResourceUsage
    n_features_in_: int
    _input_offset: FloatArray
    _input_scale: FloatArray | None
    _circuit: QuantumCircuit
    _observable: _Observables
    _parameters: tuple[Parameter, ...]
    _n_feature_parameters: int

    #: Cache of the compiled circuit; never pickled.
    _compiled: CompiledCircuit | None = None
    #: Set on unpickled models whose backend was dropped; cleared by :meth:`attach`.
    _backend_detached: bool = False

    estimator: BaseEstimatorV2 | ExpectationEngine | None
    pass_manager: PassManagerLike | None
    precision: float | None
    max_circuit_executions: int | None
    input_scaling: str | None
    clip_inputs: bool
    optimizer: str | BaseOptimizer
    max_iter: int
    learning_rate_init: float | None
    learning_rate: float | str
    batch_size: int | None
    initial_weights: ArrayLike | None
    random_state: int | np.random.RandomState | None

    _parameter_constraints: ClassVar[dict[str, Any]] = dict(_TRAINING_CONSTRAINTS)

    # ------------------------------------------------------------------ to implement

    def _build(
        self, n_features: int
    ) -> tuple[QuantumCircuit, tuple[Parameter, ...], tuple[Parameter, ...], _Observables]:
        """Return ``(circuit, feature_parameters, weight_parameters, observable)``."""
        raise NotImplementedError

    @property
    def feature_capacity(self) -> int | None:
        """Largest number of input features this learner can encode (``None``: no fixed limit).

        :class:`~qascade.boosting.QNNBoostRegressor` and
        :class:`~qascade.boosting.QNNBoostClassifier` use it to cap the random feature
        subset of every stage.
        """
        raise NotImplementedError

    @property
    def observable_(self) -> SparsePauliOp | tuple[SparsePauliOp, ...]:
        """The measured observable of the fitted circuit.

        A tuple with one observable per output for the multi-output learner used by
        ``QNNBoostClassifier(multiclass="shared")``. It is not part of :meth:`to_qasm3`, whose
        program only prepares the state.
        """
        check_is_fitted(self)
        observable = self._observable
        return tuple(observable) if isinstance(observable, list) else observable

    # ------------------------------------------------------------------ sklearn protocol

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = False
        tags.input_tags.allow_nan = False
        tags.target_tags.multi_output = False
        tags.target_tags.single_output = True
        return tags

    def __sklearn_clone__(self) -> Self:
        """Clone the parameters, sharing ``estimator`` and ``pass_manager`` by reference."""
        params = self.get_params(deep=False)
        new_params = {
            name: value if name in _BACKEND_PARAMS else clone(value, safe=False)
            for name, value in params.items()
        }
        new = type(self)(**new_params)
        if hasattr(self, "_metadata_request"):
            new._metadata_request = copy.deepcopy(self._metadata_request)
        return new

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        for name, value in self.__dict__.items():
            if name == "_compiled":
                continue  # rebuilt on demand
            new.__dict__[name] = value if name in _BACKEND_PARAMS else copy.deepcopy(value, memo)
        return new

    def __getstate__(self) -> dict[str, Any]:
        state: dict[str, Any] = dict(super().__getstate__())
        attached = any(state.get(name) is not None for name in _BACKEND_PARAMS)
        for name in _BACKEND_PARAMS:
            state[name] = None
        state.pop("_compiled", None)
        if attached and "weights_" in state:
            state["_backend_detached"] = True
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Models saved by 0.1.0rc1 store ``learning_rate`` (default 0.1) and no
        # ``learning_rate_init``; migrate them so ``get_params`` and ``clone`` work.
        if "clip_inputs" not in state:  # saved before ``clip_inputs`` existed
            state = dict(state)
            state["clip_inputs"] = False
        if "reuploading" not in state and "reuploading" in self._get_param_names():
            state = dict(state)  # saved before data re-uploading existed
            state["reuploading"] = 1
        if "max_circuit_executions" not in state:  # saved before the budget existed
            state = dict(state)
            state["max_circuit_executions"] = None
        if "budget_exhausted_" not in state and "weights_" in state:
            state = dict(state)
            state["budget_exhausted_"] = False
        if "learning_rate_init" not in state:
            state = dict(state)
            old = state.get("learning_rate", 0.1)
            state["learning_rate_init"] = None if old == 0.1 else old
            state["learning_rate"] = "deprecated"
        super().__setstate__(state)

    def attach(
        self,
        estimator: BaseEstimatorV2 | ExpectationEngine | None = None,
        pass_manager: PassManagerLike | None = None,
    ) -> Self:
        """Attach an execution backend, for example after loading a pickled model.

        Pickling drops ``estimator`` and ``pass_manager`` (a backend connection cannot be
        saved). A fitted model that was trained with a backend refuses to predict after
        loading until this method is called; ``attach()`` with no arguments selects the
        built-in exact simulator.

        Parameters
        ----------
        estimator : None, qiskit.primitives.BaseEstimatorV2 or ExpectationEngine, default=None
            The backend, as for the ``estimator`` parameter.
        pass_manager : object with a ``run(circuit)`` method, optional
            Transpilation for an Estimator primitive, as for the ``pass_manager`` parameter.

        Returns
        -------
        self
            The learner, for chaining.

        Examples
        --------
        >>> import pickle
        >>> import numpy as np
        >>> X = np.linspace(0, 1, 20).reshape(-1, 1)
        >>> model = QNNRegressor(n_qubits=2, max_iter=5, random_state=0).fit(X, X[:, 0])
        >>> restored = pickle.loads(pickle.dumps(model)).attach()
        >>> bool(np.allclose(restored.predict(X), model.predict(X)))
        True
        """
        self.estimator = estimator
        self.pass_manager = pass_manager
        self._compiled = None
        self._backend_detached = False
        return self

    # ------------------------------------------------------------------ helpers

    def _resolve_learning_rate_init(self) -> float | None:
        """Return ``learning_rate_init``, taking the deprecated ``learning_rate`` alias."""
        old = self.learning_rate
        if isinstance(old, str) and old == "deprecated":
            return self.learning_rate_init
        if self.learning_rate_init is not None:
            raise ValueError(
                f"learning_rate and learning_rate_init are both set on {type(self).__name__}; "
                "learning_rate is the deprecated name of learning_rate_init, so set only "
                "learning_rate_init."
            )
        warnings.warn(
            f"The parameter learning_rate of {type(self).__name__} was deprecated in qascade "
            "0.2 and will be removed in 1.0. Use learning_rate_init instead, for example "
            f"{type(self).__name__}(learning_rate_init={old!r}).",
            FutureWarning,
            stacklevel=5,
        )
        return float(old)

    def _make_optimizer(self) -> BaseOptimizer | None:
        """Return the optimiser to use, or None when ``max_iter == 0`` (no weight training)."""
        learning_rate_init = self._resolve_learning_rate_init()
        if self.max_iter == 0:
            return None
        is_adam = not isinstance(self.optimizer, BaseOptimizer) and (
            self.optimizer.strip().lower() == "adam"
        )
        if learning_rate_init is not None and not is_adam:
            warnings.warn(
                f"learning_rate_init={learning_rate_init!r} is ignored because optimizer="
                f"{self.optimizer!r} is not 'adam'; it only sets the step size of Adam. Set "
                "the step size on the optimiser instead, for example SPSA(learning_rate=...).",
                UserWarning,
                stacklevel=4,
            )
        if isinstance(self.optimizer, BaseOptimizer):
            return get_optimizer(self.optimizer)
        return get_optimizer(
            self.optimizer,
            max_iter=self.max_iter,
            learning_rate=learning_rate_init if is_adam else None,
        )

    def _initial_weights(self, n_weights: int, rng: np.random.RandomState) -> FloatArray:
        if self.initial_weights is None:
            return np.asarray(rng.uniform(-np.pi, np.pi, size=n_weights), dtype=np.float64)
        weights = np.array(self.initial_weights, dtype=np.float64)
        if weights.shape != (n_weights,):
            raise ValueError(
                f"initial_weights must have shape ({n_weights},), one value per weight "
                f"parameter; got shape {weights.shape}."
            )
        if not np.all(np.isfinite(weights)):
            raise ValueError("initial_weights contains NaN or infinite values.")
        return weights

    def _scale_inputs(self, X: FloatArray, clip: bool = False) -> FloatArray:
        if self._input_scale is None:
            return X
        angles = (X - self._input_offset) * self._input_scale
        return np.clip(angles, 0.0, np.pi) if clip else angles

    def _derive_parameters(self, angles: FloatArray) -> FloatArray:
        """Feature-parameter values for scaled angles.

        The identity unless the circuit declared ``metadata["feature_transform"]`` (a feature
        map with derived parameters such as the products of ZZ maps). Learners pickled before
        the hook existed have no attribute and behave as before.
        """
        transform = getattr(self, "_feature_transform", None)
        return angles if transform is None else np.asarray(transform(angles), dtype=np.float64)

    def _get_compiled(self) -> CompiledCircuit:
        """Return the cached compiled circuit, recompiling after unpickling or deep copying."""
        if self._compiled is None:
            if self._backend_detached:
                raise QascadeError(
                    f"This {type(self).__name__} was saved with an execution backend, which is "
                    "never stored. Call attach(estimator=...) to re-attach one, or attach() to "
                    "use the built-in exact simulator."
                )
            primitive = isinstance(self.estimator, BaseEstimatorV2)
            engine = resolve_engine(
                self.estimator,
                self.pass_manager if primitive else None,
                self.precision if primitive else None,
            )
            self._compiled = engine.compile(self._circuit, self._observable, self._parameters)
        return self._compiled

    def _outputs(self, angles: FloatArray) -> FloatArray:
        """Evaluate the circuit at the fitted weights for feature angles; update ``usage_``."""
        compiled = self._get_compiled()
        values = np.empty((angles.shape[0], compiled.num_parameters), dtype=np.float64)
        values[:, : self._n_feature_parameters] = angles
        values[:, self._n_feature_parameters :] = self.weights_
        out, used = compiled._expectation_with_usage(values)
        with _USAGE_LOCK:
            self.usage_ += used
        return out

    # ------------------------------------------------------------------ fit / predict

    @_fit_context_typed
    def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """Train the circuit weights and the affine readout.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training inputs.
        y : array-like of shape (n_samples,)
            Targets.
        sample_weight : array-like of shape (n_samples,), optional
            Non-negative row weights; rows with weight 0 are ignored entirely (they cost no
            circuit executions and do not affect the input scaling).

        Returns
        -------
        self
            The fitted learner.

        Raises
        ------
        NotSupportedError
            If a gradient-based optimiser is used with a circuit or engine that cannot provide
            gradients (use ``optimizer="spsa"``), or the engine cannot run the circuit.
        ValueError
            For invalid inputs, ``clip_inputs=True`` without ``input_scaling="minmax"``, a
            feature count the circuit cannot encode, or invalid ``initial_weights``.
        """
        if self.clip_inputs and self.input_scaling is None:
            raise ValueError('clip_inputs=True requires input_scaling="minmax".')
        X_arr, y_arr = self._validate_data_xy(X, y)
        sw = _check_sample_weight(sample_weight, X_arr, dtype=np.float64, ensure_non_negative=True)
        if not sw.sum() > 0:  # pragma: no cover - scikit-learn usually rejects this first
            raise ValueError("sample_weight must have a positive sum.")
        keep = sw > 0
        X_fit, y_fit, sw_fit = X_arr[keep], y_arr[keep], sw[keep]

        # Inputs -> angles.
        if self.input_scaling == "minmax":
            low = X_fit.min(axis=0)
            span = X_fit.max(axis=0) - low
            safe_span = np.where(span > 0, span, 1.0)
            self._input_offset = low
            self._input_scale = np.where(span > 0, np.pi / safe_span, 0.0)
        else:
            self._input_offset = np.zeros(X_arr.shape[1])
            self._input_scale = None
        angles = self._scale_inputs(X_fit)

        # Target standardisation.
        target = self._standardise_target(y_fit, sw_fit)

        # Circuit and engine.
        circuit, features, weights, observable = self._build(X_arr.shape[1])
        self._circuit = circuit
        self._observable = observable
        self._parameters = (*features, *weights)
        self._n_feature_parameters = len(features)
        # Derived feature parameters (ZZ and IQP maps): see ``_derive_parameters``.
        self._feature_transform = (circuit.metadata or {}).get("feature_transform")
        angles = self._derive_parameters(angles)
        self._backend_detached = False
        engine = resolve_engine(self.estimator, self.pass_manager, self.precision)
        compiled = engine.compile(circuit, observable, self._parameters)
        self._compiled = compiled

        optimizer = self._make_optimizer()
        if isinstance(optimizer, SequentialMinimizer) and optimizer.frequency == "auto":
            optimizer = clone(optimizer).set_params(
                frequency=_weight_frequency(circuit, self._parameters, len(features))
            )
        if optimizer is not None and optimizer.accepts_gradient and not compiled.supports_gradient:
            raise NotSupportedError(
                f"optimizer={self.optimizer!r} needs gradients, but this circuit cannot be "
                f"differentiated by {type(engine).__name__} (it contains a gate that is not a "
                "Pauli rotation with an angle affine in one parameter). Use optimizer='spsa' "
                "(or 'cobyla'), or decompose the circuit into rx/ry/rz/cx gates."
            )

        rng = check_random_state(self.random_state)
        w0 = self._initial_weights(len(weights), rng)
        generator = np.random.default_rng(int(rng.randint(_MAX_SEED)))
        objective = _WeightedMSE(compiled, angles, target, sw_fit, self.batch_size, generator)

        budget = self.max_circuit_executions
        start_executions = compiled.usage.circuit_executions
        readout_cost = compiled.execution_cost(angles.shape[0])
        if budget is not None and budget < readout_cost:
            raise ValueError(
                f"max_circuit_executions={budget} cannot pay for the closed-form readout, which "
                f"needs {readout_cost} circuit executions (one per training row). Raise the "
                "budget or use fewer training rows."
            )
        self.budget_exhausted_ = False

        if optimizer is None:
            self.weights_ = w0
            self.n_iter_ = 0
            self.loss_curve_ = []
        else:
            value_fn: Callable[[FloatArray], float] = objective.value
            gradient_fn: Callable[[FloatArray], tuple[float, FloatArray]] | None = (
                objective.value_and_gradient if optimizer.accepts_gradient else None
            )
            completed_x: FloatArray = w0
            completed_values: list[float] = []

            if budget is not None:
                allowed = budget - readout_cost

                def check(gradient: bool) -> None:
                    cost = compiled.execution_cost(
                        objective.rows.size, gradient=gradient, wrt=objective.wrt
                    )
                    if compiled.usage.circuit_executions - start_executions + cost > allowed:
                        raise _BudgetExhaustedError

                def budgeted_value(weights: FloatArray) -> float:
                    check(False)
                    return objective.value(weights)

                def budgeted_gradient(weights: FloatArray) -> tuple[float, FloatArray]:
                    check(True)
                    return objective.value_and_gradient(weights)

                value_fn = budgeted_value
                gradient_fn = budgeted_gradient if gradient_fn is not None else None

            def on_iteration(iteration: int, x: FloatArray, value: float) -> None:
                nonlocal completed_x
                completed_x = x
                completed_values.append(float(value))
                if objective.batch_size is not None:
                    objective.resample()

            use_callback = objective.batch_size is not None or budget is not None
            try:
                result = optimizer.minimize(
                    value_fn,
                    w0,
                    value_and_gradient=gradient_fn,
                    rng=generator,
                    callback=on_iteration if use_callback else None,
                )
            except _BudgetExhaustedError:
                self.budget_exhausted_ = True
                self.weights_ = np.asarray(completed_x, dtype=np.float64)
                self.n_iter_ = len(completed_values)
                self.loss_curve_ = completed_values
            else:
                self.weights_ = np.asarray(result.x, dtype=np.float64)
                self.n_iter_ = int(result.n_iter)
                self.loss_curve_ = [float(v) for v in result.history]

        # Closed-form weighted least-squares readout a * <O> + b.
        self.usage_ = compiled.usage.copy()
        outputs = self._outputs(angles)
        self.readout_ = self._fit_readout(outputs, y_fit, sw_fit)
        return self

    # Hooks that the multi-output learner overrides; these are the behaviour of QNNRegressor
    # and CircuitRegressor.

    def _validate_data_xy(self, X: ArrayLike, y: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Validate ``X`` and ``y`` and return them as float arrays."""
        return cast(
            "tuple[FloatArray, FloatArray]",
            validate_data(self, X, y, dtype=np.float64, y_numeric=True),
        )

    @staticmethod
    def _standardise_target(y_fit: FloatArray, sw_fit: FloatArray) -> FloatArray:
        """``(y - mean) / scale`` with ``scale = max |y - mean|`` (1 if 0), in ``[-1, 1]``."""
        mean = float(np.average(y_fit, weights=sw_fit))
        scale = float(np.max(np.abs(y_fit - mean)))
        if not scale > 0:
            scale = 1.0
        return (y_fit - mean) / scale

    @staticmethod
    def _fit_readout(outputs: FloatArray, y_fit: FloatArray, sw_fit: FloatArray) -> Any:
        """Weighted least-squares ``(slope, intercept)`` of ``y`` on the circuit outputs."""
        out_mean = float(np.average(outputs, weights=sw_fit))
        y_mean = float(np.average(y_fit, weights=sw_fit))
        centred = outputs - out_mean
        variance = float(np.average(centred * centred, weights=sw_fit))
        if variance > _MIN_OUTPUT_VARIANCE:
            slope = float(np.average(centred * (y_fit - y_mean), weights=sw_fit)) / variance
        else:
            slope = 0.0
        return (slope, y_mean - slope * out_mean)

    def predict(self, X: ArrayLike) -> FloatArray:
        """Predict ``a * <O>(x, weights_) + b`` for each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Inputs.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predictions. The circuit evaluations are added to ``usage_``.
        """
        check_is_fitted(self)
        X_arr = validate_data(self, X, reset=False, dtype=np.float64)
        angles = self._derive_parameters(self._scale_inputs(X_arr, clip=self.clip_inputs))
        outputs = self._outputs(angles)
        slope, intercept = self.readout_
        return np.asarray(slope * outputs + intercept, dtype=np.float64)

    def feature_parameter_values(self, X: ArrayLike) -> FloatArray:
        """Values of the feature parameters of the fitted circuit for raw inputs ``X``.

        These are the angles that :meth:`predict` feeds to the circuit: the input scaling
        fitted at ``fit`` (with clipping if ``clip_inputs=True``), then the derived-feature
        transform of the ``"zz"`` and ``"iqp"`` maps. Column ``j`` is the value of the ``j``-th
        feature parameter, the one :meth:`to_qasm3` declares as an input.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Raw inputs, as for :meth:`predict`.

        Returns
        -------
        ndarray of shape (n_samples, n_feature_parameters)
            Feature-parameter values. ``n_feature_parameters`` equals ``n_features`` unless the
            feature map derives parameters (``"zz"`` and ``"iqp"`` maps), then it is larger.
            No circuit is executed.

        Examples
        --------
        >>> import numpy as np
        >>> X = np.linspace(0, 1, 20).reshape(-1, 1)
        >>> model = QNNRegressor(n_qubits=2, max_iter=5, random_state=0).fit(X, X[:, 0])
        >>> model.feature_parameter_values(X[:3]).shape
        (3, 1)
        """
        check_is_fitted(self)
        X_arr = validate_data(self, X, reset=False, dtype=np.float64)
        angles = self._derive_parameters(self._scale_inputs(X_arr, clip=self.clip_inputs))
        return np.asarray(angles, dtype=np.float64)

    def to_qasm3(self) -> str:
        """Export the fitted circuit as an OpenQASM 3 program, with the trained weights bound.

        The trained weights ``weights_`` are bound to their values and the feature parameters
        stay free. The program is what :func:`qiskit.qasm3.dumps` writes for that circuit: each
        feature parameter is declared as ``input float[64] <name>;`` and the state is prepared
        by the gates that follow. The declared name is the circuit parameter's name, with each
        character that is not a letter, digit or underscore replaced by ``_``, and a leading
        ``_`` added when the result is not a valid identifier. For the default
        ``QNNRegressor`` feature map the input ``x[0]`` is declared as ``_x_0_``. The
        declarations follow qiskit's parameter order, which need not be the feature order, so
        bind the inputs by name.

        The values to bind are the feature-parameter values of :meth:`feature_parameter_values`,
        which are the angles after the input scaling (and after the derived-feature transform
        of the ``"zz"`` and ``"iqp"`` maps), not the raw features. The expectation value of
        the program's state under :attr:`observable_` is the circuit output ``<O>``. The
        classical affine readout ``a * <O> + b`` (and the target scaling) is not part of the
        program, and neither is the observable.

        Returns
        -------
        str
            The OpenQASM 3 program, starting with ``OPENQASM 3.0;``.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If the learner is not fitted.

        Examples
        --------
        >>> import numpy as np
        >>> X = np.linspace(0, 1, 20).reshape(-1, 1)
        >>> model = QNNRegressor(n_qubits=2, max_iter=5, random_state=0).fit(X, X[:, 0])
        >>> program = model.to_qasm3()
        >>> program.startswith("OPENQASM 3.0;")
        True
        >>> "input float[64] _x_0_;" in program
        True
        """
        check_is_fitted(self)
        weight_params = self._parameters[self._n_feature_parameters :]
        in_circuit = set(self._circuit.parameters)
        values = {
            param: float(value)
            for param, value in zip(weight_params, self.weights_, strict=True)
            if param in in_circuit
        }
        return str(qasm3.dumps(self._circuit.assign_parameters(values)))


class CircuitRegressor(_BaseCircuitRegressor):
    """Regressor whose model is a user-supplied parameterised circuit.

    The circuit's parameters are split into feature parameters (bound to the scaled inputs,
    one per feature) and weight parameters (trained). See the module docstring for the
    training procedure. To write the circuit in Cirq or PennyLane, convert it with
    :func:`qascade.interop.from_cirq` or :func:`qascade.interop.from_pennylane`, which return
    the three leading arguments.

    Parameters
    ----------
    circuit : qiskit.QuantumCircuit
        The circuit, acting on the all-zero state. Every circuit parameter must be a feature
        or a weight parameter.
    feature_parameters : sequence of qiskit.circuit.Parameter
        Parameters bound to the input features, in feature order; the training data must have
        exactly this many features.
    weight_parameters : sequence of qiskit.circuit.Parameter
        Trainable parameters, in the order of ``weights_``.
    observable : qiskit.quantum_info.SparsePauliOp, optional
        Measured observable. Default: mean ``Z`` over ``circuit.metadata["readout_qubits"]``
        if the circuit has that entry, otherwise over all qubits.
    input_scaling : {"minmax"} or None, default="minmax"
        ``"minmax"`` maps each feature to ``[0, pi]`` using the training rows (constant
        features map to 0); ``None`` passes the values through as angles.
    clip_inputs : bool, default=False
        Clip the scaled angles to ``[0, pi]`` at prediction time (like
        ``MinMaxScaler(clip=True)``). Without it, a value outside the training range becomes an
        angle outside ``[0, pi]``; rotations are periodic, so it folds back onto the range
        (a value below the minimum then behaves like one above the maximum, and so on).
        With clipping, such values behave like the nearest training extreme. Requires
        ``input_scaling="minmax"``; training is unaffected.
    optimizer : str or BaseOptimizer, default="adam"
        ``"adam"``, ``"spsa"``, ``"sequential"`` (alias ``"rotosolve"``), ``"cobyla"`` or
        ``"lbfgs"`` (see :func:`qascade.optimizers.get_optimizer`), or an optimiser instance,
        which is cloned and used with its own settings (``max_iter`` and ``learning_rate_init``
        then only matter through ``max_iter=0``). Gradient-based optimisers need a circuit the
        engine can differentiate; otherwise use ``"spsa"``. ``"sequential"`` is
        :class:`~qascade.optimizers.SequentialMinimizer`, a gradient-free sweep over the
        weights; its ``frequency="auto"`` is set from the circuit as twice the largest number
        of rotations a weight enters (a shared QCNN weight enters several), and needs every
        weight to enter only Pauli rotations with integer slopes, else pass an integer
        ``SequentialMinimizer(frequency=...)``.
    max_iter : int, default=50
        Optimiser iterations for a named optimiser. ``0`` skips weight training: only the
        readout is fitted, at the initial weights.
    learning_rate_init : float or None, default=None
        Initial step size of Adam. ``None`` keeps the optimiser's own default (0.1). Only used
        when ``optimizer='adam'``; with another named optimiser or an optimiser instance a
        value other than ``None`` is ignored and a ``UserWarning`` says so (SPSA calibrates
        its gain; pass ``SPSA(learning_rate=...)`` to fix it).
    batch_size : int or None, default=None
        Rows per mini-batch, redrawn uniformly without replacement once per optimiser
        iteration; ``None`` uses every row. Intended for Adam and SPSA.
    initial_weights : array-like of shape (n_weights,), optional
        Starting weights; by default drawn uniformly from ``[-pi, pi)`` using
        ``random_state``.
    estimator : None, qiskit.primitives.BaseEstimatorV2 or ExpectationEngine, default=None
        Execution backend: ``None`` is the built-in exact simulator, an Estimator V2 primitive
        is wrapped in a :class:`~qascade.execution.PrimitiveEngine`, an engine is used as is. To
        send at most ``n`` parameter sets per PUB, pass
        ``PrimitiveEngine(estimator, pass_manager=..., max_batch_size=n)`` (``pass_manager`` and
        ``precision`` then go to the engine, not the learner).
        Shared by reference when cloned; never pickled.
    pass_manager : object with a ``run(circuit)`` method, optional
        Transpilation for an Estimator primitive (hardware needs ISA circuits). Shared by
        reference when cloned; never pickled.
    precision : float, optional
        Run-level ``precision`` passed to an Estimator primitive.
    max_circuit_executions : int or None, default=None
        Hard cap on the circuit executions spent by one ``fit`` call, readout included
        (``usage_.circuit_executions`` never exceeds it). The closed-form readout needs one
        execution per training row, so that cost is reserved first (a smaller budget raises
        ``ValueError``); the optimiser may use the rest. Before every evaluation of the loss
        the learner checks that its cost still fits and otherwise stops the optimisation; the
        weights are then those of the last completed iteration (the initial weights if none
        completed), ``n_iter_`` and ``loss_curve_`` cover completed iterations only, and
        ``budget_exhausted_`` is True. ``None`` means no cap. The boosters set this
        automatically; later ``predict`` calls are not counted.
    random_state : int, RandomState instance or None, default=None
        Seeds the initial weights, the optimiser and the mini-batches. With an int and an
        exact engine, ``fit`` is deterministic.
    learning_rate : float, default="deprecated"
        Old name of ``learning_rate_init``.

        .. deprecated:: 0.2
            Use ``learning_rate_init``. Removed in 1.0. Setting both raises ``ValueError``.

    Attributes
    ----------
    weights_ : ndarray of shape (n_weights,)
        Trained circuit weights, in the order of the weight parameters.
    readout_ : tuple of (float, float)
        Slope ``a`` and intercept ``b`` of the affine readout.
    n_iter_ : int
        Optimiser iterations performed.
    budget_exhausted_ : bool
        Whether ``max_circuit_executions`` stopped the optimisation before it finished.
    loss_curve_ : list of float
        Training loss (standardised target, current mini-batch) per iteration.
    usage_ : ResourceUsage
        Circuit resources used by training, the readout fit and every later ``predict``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Feature names, when ``X`` had string column names.

    Examples
    --------
    >>> import numpy as np
    >>> from qiskit.circuit import ParameterVector, QuantumCircuit
    >>> x, w = ParameterVector("x", 1), ParameterVector("w", 2)
    >>> qc = QuantumCircuit(1)
    >>> _ = qc.ry(x[0], 0)
    >>> _ = qc.ry(w[0], 0)
    >>> _ = qc.rz(w[1], 0)
    >>> X = np.linspace(-1, 1, 30).reshape(-1, 1)
    >>> model = CircuitRegressor(qc, x, w, random_state=0).fit(X, np.sin(X[:, 0]))
    >>> model.score(X, np.sin(X[:, 0])) > 0.9
    True
    """

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        **_TRAINING_CONSTRAINTS,
        "circuit": [QuantumCircuit],
        "feature_parameters": "no_validation",
        "weight_parameters": "no_validation",
        "observable": "no_validation",
    }

    def __init__(
        self,
        circuit: QuantumCircuit,
        feature_parameters: Sequence[Parameter],
        weight_parameters: Sequence[Parameter],
        observable: SparsePauliOp | None = None,
        *,
        input_scaling: str | None = "minmax",
        clip_inputs: bool = False,
        optimizer: str | BaseOptimizer = "adam",
        max_iter: int = 50,
        learning_rate_init: float | None = None,
        batch_size: int | None = None,
        initial_weights: ArrayLike | None = None,
        estimator: BaseEstimatorV2 | ExpectationEngine | None = None,
        pass_manager: PassManagerLike | None = None,
        precision: float | None = None,
        max_circuit_executions: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        learning_rate: float | str = "deprecated",
    ) -> None:
        self.circuit = circuit
        self.feature_parameters = feature_parameters
        self.weight_parameters = weight_parameters
        self.observable = observable
        self.input_scaling = input_scaling
        self.clip_inputs = clip_inputs
        self.optimizer = optimizer
        self.max_iter = max_iter
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.initial_weights = initial_weights
        self.estimator = estimator
        self.pass_manager = pass_manager
        self.precision = precision
        self.max_circuit_executions = max_circuit_executions
        self.random_state = random_state
        self.learning_rate = learning_rate

    @property
    def feature_capacity(self) -> int | None:
        """Number of feature parameters: the learner encodes exactly this many features.

        Examples
        --------
        >>> from qiskit.circuit import ParameterVector, QuantumCircuit
        >>> from qascade.learners import CircuitRegressor
        >>> x, w = ParameterVector("x", 2), ParameterVector("w", 1)
        >>> qc = QuantumCircuit(2)
        >>> _ = qc.ry(x[0], 0)
        >>> _ = qc.ry(x[1], 1)
        >>> _ = qc.rz(w[0], 0)
        >>> CircuitRegressor(qc, x, w).feature_capacity
        2
        """
        return len(self.feature_parameters)

    def _build(
        self, n_features: int
    ) -> tuple[QuantumCircuit, tuple[Parameter, ...], tuple[Parameter, ...], _Observables]:
        features = _check_parameters(self.feature_parameters, "feature_parameters")
        weights = _check_parameters(self.weight_parameters, "weight_parameters")
        if len(features) != n_features:
            raise ValueError(
                f"X has {n_features} features but the circuit has {len(features)} feature "
                "parameters; they must match. Select features first, or use a circuit with one "
                "feature parameter per feature."
            )
        common = set(features) & set(weights)
        if common:
            names = sorted(p.name for p in common)
            raise ValueError(f"Parameters {names} are both feature and weight parameters.")
        missing = set(self.circuit.parameters) - set(features) - set(weights)
        if missing:
            names = sorted(p.name for p in missing)
            raise ValueError(
                f"Circuit parameters {names} are neither feature nor weight parameters; list "
                "them in feature_parameters or weight_parameters, or assign them first."
            )
        observable = (
            _default_observable(self.circuit) if self.observable is None else self.observable
        )
        return self.circuit, features, weights, observable


class QNNRegressor(_BaseCircuitRegressor):
    """Regressor whose model is a feature map followed by a QCNN (the default weak learner).

    The circuit is built at ``fit`` time for the number of features in ``X``: by default
    :func:`~qascade.circuits.angle_feature_map` (feature ``j`` as an ``ry`` angle on qubit
    ``j``, features repeated cyclically when there are fewer features than qubits) followed by
    :func:`~qascade.circuits.qcnn_ansatz`, measured with the mean ``Z`` of the readout qubits.
    See the module docstring for the training procedure.

    Parameters
    ----------
    n_qubits : int, default=4
        Number of qubits.
    depth : int or None, default=None
        QCNN levels (``None`` pools down to one qubit, see
        :func:`~qascade.circuits.qcnn_ansatz`) or, for ``"hardware_efficient"``, the number of
        rotation-plus-entangler blocks (``None`` means 2). Ignored by other ansatze.
    conv_reps : int, default=1
        Convolution layers per level. Used by the ``"qcnn"`` ansatz only;
        ``"hardware_efficient"`` raises ``ValueError`` at ``fit`` for another value.
    share_weights : bool, default=True
        One parameter set per layer (True) or per block (False). Used by the ``"qcnn"``
        ansatz only; ``"hardware_efficient"`` raises ``ValueError`` at ``fit`` for False.
    feature_map : "angle", "zz", "iqp" or callable, default="angle"
        A name, or a callable ``(n_qubits, n_features) -> QuantumCircuit`` whose parameters
        are the features (their sorted order is the feature order, as for a
        ``ParameterVector``). A map with derived parameters (``"zz"`` and ``"iqp"``: products
        of features) puts a callable in ``circuit.metadata["feature_transform"]`` that maps the
        scaled ``(n, n_features)`` angles to the ``(n, n_parameters)`` parameter values; the
        learner applies it when fitting and predicting. Pass
        ``functools.partial(zz_feature_map, reps=1)`` to change a map's options.
    ansatz : "qcnn", "hardware_efficient" or callable, default="qcnn"
        A name (including names added with :func:`~qascade.circuits.register_ansatz`), or a
        callable ``(n_qubits) -> QuantumCircuit`` whose parameters are the weights. Its
        parameter names must differ from the feature map's.
    reuploading : int, default=1
        Number of times the feature map is applied (data re-uploading). The map is applied
        before each of the first ``reuploading`` blocks of the ansatz, always with the same
        feature parameters, so ``1`` (the default) is the plain map-then-ansatz circuit.
        Needs an ansatz with marked blocks (``"hardware_efficient"``, at most ``depth``
        re-uploads); the ``"qcnn"`` ansatz raises ``ValueError`` for values above 1.
    observable : qiskit.quantum_info.SparsePauliOp, optional
        Measured observable. Default: mean ``Z`` over the ansatz's
        ``metadata["readout_qubits"]`` if present, otherwise over all qubits.
    input_scaling : {"minmax"} or None, default="minmax"
        ``"minmax"`` maps each feature to ``[0, pi]`` using the training rows (constant
        features map to 0); ``None`` passes the values through as angles.
    clip_inputs : bool, default=False
        Clip the scaled angles to ``[0, pi]`` at prediction time (like
        ``MinMaxScaler(clip=True)``). Without it, a value outside the training range becomes an
        angle outside ``[0, pi]``; rotations are periodic, so it folds back onto the range
        (a value below the minimum then behaves like one above the maximum, and so on).
        With clipping, such values behave like the nearest training extreme. Requires
        ``input_scaling="minmax"``; training is unaffected.
    optimizer : str or BaseOptimizer, default="adam"
        ``"adam"``, ``"spsa"``, ``"sequential"`` (alias ``"rotosolve"``), ``"cobyla"`` or
        ``"lbfgs"`` (see :func:`qascade.optimizers.get_optimizer`), or an optimiser instance,
        which is cloned and used with its own settings (``max_iter`` and ``learning_rate_init``
        then only matter through ``max_iter=0``). Gradient-based optimisers need a circuit the
        engine can differentiate; otherwise use ``"spsa"``. ``"sequential"`` is
        :class:`~qascade.optimizers.SequentialMinimizer`, a gradient-free sweep over the
        weights; its ``frequency="auto"`` is set from the circuit as twice the largest number
        of rotations a weight enters (a shared QCNN weight enters several), and needs every
        weight to enter only Pauli rotations with integer slopes, else pass an integer
        ``SequentialMinimizer(frequency=...)``.
    max_iter : int, default=50
        Optimiser iterations for a named optimiser. ``0`` skips weight training: only the
        readout is fitted, at the initial weights.
    learning_rate_init : float or None, default=None
        Initial step size of Adam. ``None`` keeps the optimiser's own default (0.1). Only used
        when ``optimizer='adam'``; with another named optimiser or an optimiser instance a
        value other than ``None`` is ignored and a ``UserWarning`` says so (SPSA calibrates
        its gain; pass ``SPSA(learning_rate=...)`` to fix it).
    batch_size : int or None, default=None
        Rows per mini-batch, redrawn uniformly without replacement once per optimiser
        iteration; ``None`` uses every row. Intended for Adam and SPSA.
    initial_weights : array-like of shape (n_weights,), optional
        Starting weights; by default drawn uniformly from ``[-pi, pi)`` using
        ``random_state``.
    estimator : None, qiskit.primitives.BaseEstimatorV2 or ExpectationEngine, default=None
        Execution backend: ``None`` is the built-in exact simulator, an Estimator V2 primitive
        is wrapped in a :class:`~qascade.execution.PrimitiveEngine`, an engine is used as is. To
        send at most ``n`` parameter sets per PUB, pass
        ``PrimitiveEngine(estimator, pass_manager=..., max_batch_size=n)`` (``pass_manager`` and
        ``precision`` then go to the engine, not the learner).
        Shared by reference when cloned; never pickled.
    pass_manager : object with a ``run(circuit)`` method, optional
        Transpilation for an Estimator primitive (hardware needs ISA circuits). Shared by
        reference when cloned; never pickled.
    precision : float, optional
        Run-level ``precision`` passed to an Estimator primitive.
    max_circuit_executions : int or None, default=None
        Hard cap on the circuit executions spent by one ``fit`` call, readout included
        (``usage_.circuit_executions`` never exceeds it). The closed-form readout needs one
        execution per training row, so that cost is reserved first (a smaller budget raises
        ``ValueError``); the optimiser may use the rest. Before every evaluation of the loss
        the learner checks that its cost still fits and otherwise stops the optimisation; the
        weights are then those of the last completed iteration (the initial weights if none
        completed), ``n_iter_`` and ``loss_curve_`` cover completed iterations only, and
        ``budget_exhausted_`` is True. ``None`` means no cap. The boosters set this
        automatically; later ``predict`` calls are not counted.
    random_state : int, RandomState instance or None, default=None
        Seeds the initial weights, the optimiser and the mini-batches. With an int and an
        exact engine, ``fit`` is deterministic.
    learning_rate : float, default="deprecated"
        Old name of ``learning_rate_init``.

        .. deprecated:: 0.2
            Use ``learning_rate_init``. Removed in 1.0. Setting both raises ``ValueError``.

    Attributes
    ----------
    weights_ : ndarray of shape (n_weights,)
        Trained circuit weights, in the order of the weight parameters.
    readout_ : tuple of (float, float)
        Slope ``a`` and intercept ``b`` of the affine readout.
    n_iter_ : int
        Optimiser iterations performed.
    budget_exhausted_ : bool
        Whether ``max_circuit_executions`` stopped the optimisation before it finished.
    loss_curve_ : list of float
        Training loss (standardised target, current mini-batch) per iteration.
    usage_ : ResourceUsage
        Circuit resources used by training, the readout fit and every later ``predict``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Feature names, when ``X`` had string column names.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.uniform(-1, 1, size=(40, 2))
    >>> y = np.sin(2 * X[:, 0]) + X[:, 1]
    >>> model = QNNRegressor(n_qubits=2, max_iter=30, random_state=0).fit(X, y)
    >>> model.feature_capacity, model.weights_.shape
    (2, (5,))
    """

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        **_TRAINING_CONSTRAINTS,
        "n_qubits": [Interval(Integral, 1, None, closed="left")],
        "depth": [None, Interval(Integral, 1, None, closed="left")],
        "conv_reps": [Interval(Integral, 1, None, closed="left")],
        "share_weights": ["boolean"],
        "feature_map": [str, callable],
        "ansatz": [str, callable],
        "reuploading": [Interval(Integral, 1, None, closed="left")],
        "observable": "no_validation",
    }

    def __init__(
        self,
        n_qubits: int = 4,
        *,
        depth: int | None = None,
        conv_reps: int = 1,
        share_weights: bool = True,
        feature_map: str | Callable[..., Any] = "angle",
        ansatz: str | Callable[..., Any] = "qcnn",
        reuploading: int = 1,
        observable: SparsePauliOp | None = None,
        input_scaling: str | None = "minmax",
        clip_inputs: bool = False,
        optimizer: str | BaseOptimizer = "adam",
        max_iter: int = 50,
        learning_rate_init: float | None = None,
        batch_size: int | None = None,
        initial_weights: ArrayLike | None = None,
        estimator: BaseEstimatorV2 | ExpectationEngine | None = None,
        pass_manager: PassManagerLike | None = None,
        precision: float | None = None,
        max_circuit_executions: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        learning_rate: float | str = "deprecated",
    ) -> None:
        self.n_qubits = n_qubits
        self.depth = depth
        self.conv_reps = conv_reps
        self.share_weights = share_weights
        self.feature_map = feature_map
        self.ansatz = ansatz
        self.reuploading = reuploading
        self.observable = observable
        self.input_scaling = input_scaling
        self.clip_inputs = clip_inputs
        self.optimizer = optimizer
        self.max_iter = max_iter
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.initial_weights = initial_weights
        self.estimator = estimator
        self.pass_manager = pass_manager
        self.precision = precision
        self.max_circuit_executions = max_circuit_executions
        self.random_state = random_state
        self.learning_rate = learning_rate

    @property
    def feature_capacity(self) -> int | None:
        """``n_qubits`` for the ``"angle"`` feature map; ``None`` (unknown) for a callable.

        Examples
        --------
        >>> from qascade.learners import QNNRegressor
        >>> QNNRegressor(n_qubits=3).feature_capacity
        3
        """
        if isinstance(self.feature_map, str):
            return int(self.n_qubits)
        return None

    def _build(
        self, n_features: int
    ) -> tuple[QuantumCircuit, tuple[Parameter, ...], tuple[Parameter, ...], _Observables]:
        n_qubits = int(self.n_qubits)
        make_map = get_feature_map(self.feature_map)
        if make_map in (angle_feature_map, zz_feature_map, iqp_feature_map) and (
            n_features > n_qubits
        ):
            kind = {angle_feature_map: "angle", zz_feature_map: "zz"}.get(make_map, "iqp")
            raise ValueError(
                f"X has {n_features} features but the {kind!r} feature map of a {n_qubits}-qubit "
                f"QNNRegressor encodes at most {n_qubits} (feature_capacity). Use more qubits, "
                "select features first, or boost it with QNNBoostRegressor, which gives each "
                "stage a random subset of at most feature_capacity features."
            )
        feature_map = make_map(n_qubits, n_features)
        make_ansatz = get_ansatz(self.ansatz)
        if make_ansatz is qcnn_ansatz:
            ansatz = qcnn_ansatz(
                n_qubits,
                depth=self.depth,
                conv_reps=self.conv_reps,
                share_weights=bool(self.share_weights),
            )
        elif make_ansatz is hardware_efficient_ansatz:
            if self.conv_reps != 1 or not self.share_weights:
                raise ValueError(
                    "conv_reps and share_weights only apply to the 'qcnn' ansatz; leave them at "
                    "their defaults (1 and True) with ansatz='hardware_efficient'."
                )
            ansatz = (
                hardware_efficient_ansatz(n_qubits)
                if self.depth is None
                else hardware_efficient_ansatz(n_qubits, depth=int(self.depth))
            )
        else:
            ansatz = make_ansatz(n_qubits)
        for name, part in (("feature_map", feature_map), ("ansatz", ansatz)):
            if not isinstance(part, QuantumCircuit):
                raise TypeError(f"{name} must return a QuantumCircuit; got {type(part).__name__}.")
            if part.num_qubits != n_qubits:
                raise ValueError(
                    f"{name} returned a circuit on {part.num_qubits} qubits; expected "
                    f"n_qubits={n_qubits}."
                )
        features = tuple(feature_map.parameters)
        weights = tuple(ansatz.parameters)
        transform = (feature_map.metadata or {}).get("feature_transform")
        expected = (
            n_features
            if transform is None
            else int(np.asarray(transform(np.zeros((1, n_features)))).shape[1])
        )
        if len(features) != expected:
            what = (
                "exactly one parameter per feature"
                if transform is None
                else "as many parameters as its feature_transform returns columns"
            )
            raise ValueError(
                f"feature_map returned a circuit with {len(features)} parameters for "
                f"{n_features} features; it must have {what}."
            )
        clash = {p.name for p in features} & {p.name for p in weights}
        if clash:
            raise ValueError(
                f"feature_map and ansatz share parameter names {sorted(clash)}; use distinct "
                "names (e.g. prefixes 'x' and 'w')."
            )
        circuit = _compose_with_reuploading(feature_map, ansatz, int(self.reuploading))
        if transform is not None:
            circuit.metadata = {**(circuit.metadata or {}), "feature_transform": transform}
        observable = _default_observable(ansatz) if self.observable is None else self.observable
        return circuit, features, weights, observable


class _SharedOutputQNNRegressor(QNNRegressor):
    """A :class:`QNNRegressor` with ``n_outputs`` targets from one circuit (private).

    Used by ``QNNBoostClassifier(multiclass="shared")``: one circuit with one set of weights
    is read out by ``K = n_outputs`` single-``Z`` observables on the first ``K`` of the
    circuit's readout qubits (``metadata["readout_qubits"]``). They commute qubit-wise, so one
    measurement basis gives all ``K`` values and a row costs as many circuit executions as for
    a single observable.

    ``fit(X, Y)`` takes ``Y`` of shape ``(n, K)``; every column is standardised like the target
    of a :class:`QNNRegressor`, and the weights minimise the *sum over the columns* of the
    weighted mean squared error between ``<Z_k>`` and the column ``k``. Afterwards one
    closed-form weighted least-squares readout ``a_k <Z_k> + b_k`` is fitted per output, so
    ``predict`` returns shape ``(n, K)``. ``readout_`` is a pair of arrays ``(a, b)`` of shape
    ``(K,)``. Everything else (optimisers, mini-batches, budgets, backends, pickling) is the
    behaviour of :class:`QNNRegressor`.

    Raises
    ------
    ValueError
        At ``fit`` if the circuit has fewer than ``K`` readout qubits, or if ``observable`` is
        set (the outputs define their own observables).
    """

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        **QNNRegressor._parameter_constraints,
        "n_outputs": [Interval(Integral, 1, None, closed="left")],
    }

    #: Measurement bases per circuit execution: single-``Z`` terms commute qubit-wise.
    _BASES_PER_ROW: ClassVar[int] = 1

    def __init__(
        self,
        n_qubits: int = 4,
        *,
        n_outputs: int = 2,
        depth: int | None = None,
        conv_reps: int = 1,
        share_weights: bool = True,
        feature_map: str | Callable[..., Any] = "angle",
        ansatz: str | Callable[..., Any] = "qcnn",
        reuploading: int = 1,
        observable: SparsePauliOp | None = None,
        input_scaling: str | None = "minmax",
        clip_inputs: bool = False,
        optimizer: str | BaseOptimizer = "adam",
        max_iter: int = 50,
        learning_rate_init: float | None = None,
        batch_size: int | None = None,
        initial_weights: ArrayLike | None = None,
        estimator: BaseEstimatorV2 | ExpectationEngine | None = None,
        pass_manager: PassManagerLike | None = None,
        precision: float | None = None,
        max_circuit_executions: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        learning_rate: float | str = "deprecated",
    ) -> None:
        super().__init__(
            n_qubits,
            depth=depth,
            conv_reps=conv_reps,
            share_weights=share_weights,
            feature_map=feature_map,
            ansatz=ansatz,
            reuploading=reuploading,
            observable=observable,
            input_scaling=input_scaling,
            clip_inputs=clip_inputs,
            optimizer=optimizer,
            max_iter=max_iter,
            learning_rate_init=learning_rate_init,
            batch_size=batch_size,
            initial_weights=initial_weights,
            estimator=estimator,
            pass_manager=pass_manager,
            precision=precision,
            max_circuit_executions=max_circuit_executions,
            random_state=random_state,
            learning_rate=learning_rate,
        )
        self.n_outputs = n_outputs

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        tags.target_tags.single_output = False
        return tags

    @classmethod
    def prediction_cost(cls, n_rows: int) -> int:
        """Circuit executions of ``predict`` on ``n_rows`` rows (one per row and basis)."""
        return int(n_rows) * cls._BASES_PER_ROW

    def _build(
        self, n_features: int
    ) -> tuple[QuantumCircuit, tuple[Parameter, ...], tuple[Parameter, ...], _Observables]:
        if self.observable is not None:
            raise ValueError(
                "observable must be None for a multi-output learner; its outputs are single-Z "
                "observables on the first n_outputs readout qubits."
            )
        circuit, features, weights, _ = super()._build(n_features)
        n_qubits = int(circuit.num_qubits)
        readout = list((circuit.metadata or {}).get("readout_qubits", range(n_qubits)))
        k = int(self.n_outputs)
        if len(readout) < k:
            raise ValueError(
                f"{k} outputs need {k} readout qubits, but this circuit reads out "
                f"{len(readout)} (qubits {readout}). Use more qubits, a shallower QCNN "
                "(a smaller depth, so fewer qubits are pooled away), or "
                "ansatz='hardware_efficient', whose readout is every qubit."
            )
        observables = [
            SparsePauliOp.from_sparse_list([("Z", [q], 1.0)], n_qubits) for q in readout[:k]
        ]
        return circuit, features, weights, observables

    def _validate_data_xy(self, X: ArrayLike, y: ArrayLike) -> tuple[FloatArray, FloatArray]:
        X_arr, Y = validate_data(self, X, y, dtype=np.float64, multi_output=True, y_numeric=True)
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim == 1:
            Y = Y[:, None]
        if Y.ndim != 2 or Y.shape[1] != int(self.n_outputs):
            raise ValueError(
                f"Y must have shape (n_samples, n_outputs={self.n_outputs}); got {Y.shape}."
            )
        return cast(FloatArray, X_arr), Y

    @staticmethod
    def _standardise_target(y_fit: FloatArray, sw_fit: FloatArray) -> FloatArray:
        mean = np.average(y_fit, weights=sw_fit, axis=0)
        scale = np.max(np.abs(y_fit - mean), axis=0)
        scale = np.where(scale > 0, scale, 1.0)
        return np.asarray((y_fit - mean) / scale, dtype=np.float64)

    @staticmethod
    def _fit_readout(outputs: FloatArray, y_fit: FloatArray, sw_fit: FloatArray) -> Any:
        out_mean = np.average(outputs, weights=sw_fit, axis=0)
        y_mean = np.average(y_fit, weights=sw_fit, axis=0)
        centred = outputs - out_mean
        variance = np.average(centred * centred, weights=sw_fit, axis=0)
        covariance = np.average(centred * (y_fit - y_mean), weights=sw_fit, axis=0)
        ok = variance > _MIN_OUTPUT_VARIANCE
        slope = np.where(ok, covariance / np.where(ok, variance, 1.0), 0.0)
        return (slope, y_mean - slope * out_mean)

    def predict(self, X: ArrayLike) -> FloatArray:
        """Predict ``a_k * <Z_k>(x, weights_) + b_k`` for every output.

        Returns
        -------
        ndarray of shape (n_samples, n_outputs)
            Predictions. The circuit evaluations are added to ``usage_`` (once per row).
        """
        return super().predict(X)
