"""Engine interfaces and resource accounting shared by all execution engines."""

from __future__ import annotations

import operator
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qascade.exceptions import NotSupportedError

if TYPE_CHECKING:  # annotation-only imports
    from qiskit.circuit import Parameter, QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp

__all__ = ["CompiledCircuit", "ExpectationEngine", "ResourceUsage"]

# Guards every update of a ``usage`` total, so concurrent calls never lose increments. One
# module-wide lock is enough: the critical sections are a few integer additions.
_USAGE_LOCK = threading.Lock()


@dataclass
class ResourceUsage:
    """Running count of the quantum resources an object has consumed.

    Both engines count in the same hardware-equivalent unit, so budgets are comparable across
    backends.

    Parameters
    ----------
    expectation_evaluations : int, default=0
        Number of (parameter set, observable) expectation values requested.
    gradient_evaluations : int, default=0
        Number of per-sample gradients requested (per observable).
    circuit_executions : int, default=0
        Hardware-equivalent circuit executions: one per expectation value, plus two per shifted
        gate occurrence per sample for a gradient (what the parameter-shift rule needs on
        hardware), whatever engine actually did the work.

    Notes
    -----
    A circuit compiled with a *sequence* of ``K`` observables counts ``K`` expectation (and
    gradient) evaluations per sample, but its circuit executions are multiplied by ``n_bases``,
    the number of qubit-wise-commuting measurement groups needed for all the observables
    together, not by ``K``: one measurement setting yields every observable of a group. For a
    single observable the counts are exactly the ones above (no basis count is applied).

    Examples
    --------
    >>> a = ResourceUsage(expectation_evaluations=2, circuit_executions=2)
    >>> b = ResourceUsage(expectation_evaluations=1, gradient_evaluations=1, circuit_executions=5)
    >>> (a + b).as_dict()
    {'expectation_evaluations': 3, 'gradient_evaluations': 1, 'circuit_executions': 7}
    >>> sum([a, b], ResourceUsage()) == a + b
    True
    """

    expectation_evaluations: int = 0
    gradient_evaluations: int = 0
    circuit_executions: int = 0

    def __add__(self, other: object) -> ResourceUsage:
        if not isinstance(other, ResourceUsage):
            return NotImplemented
        return ResourceUsage(
            expectation_evaluations=self.expectation_evaluations + other.expectation_evaluations,
            gradient_evaluations=self.gradient_evaluations + other.gradient_evaluations,
            circuit_executions=self.circuit_executions + other.circuit_executions,
        )

    def __radd__(self, other: object) -> ResourceUsage:
        # Lets the built-in ``sum`` work without an explicit start value.
        if isinstance(other, int) and not isinstance(other, bool) and other == 0:
            return self.copy()
        return NotImplemented

    def __iadd__(self, other: object) -> ResourceUsage:
        if not isinstance(other, ResourceUsage):
            return NotImplemented
        self.expectation_evaluations += other.expectation_evaluations
        self.gradient_evaluations += other.gradient_evaluations
        self.circuit_executions += other.circuit_executions
        return self

    def copy(self) -> ResourceUsage:
        """Return an independent copy.

        Returns
        -------
        ResourceUsage
            A new object with the same counts.

        Examples
        --------
        >>> usage = ResourceUsage(circuit_executions=3)
        >>> clone = usage.copy()
        >>> clone.circuit_executions += 1
        >>> usage.circuit_executions, clone.circuit_executions
        (3, 4)
        """
        return ResourceUsage(**self.as_dict())

    def as_dict(self) -> dict[str, int]:
        """Return the counts as a plain dictionary.

        Returns
        -------
        dict of str to int
            Field name to count, in declaration order.

        Examples
        --------
        >>> ResourceUsage(gradient_evaluations=1).as_dict()
        {'expectation_evaluations': 0, 'gradient_evaluations': 1, 'circuit_executions': 0}
        """
        return {f.name: int(getattr(self, f.name)) for f in fields(self)}


class CompiledCircuit(ABC):
    """One circuit and one observable (or several), ready for repeated evaluation.

    Instances are created by :meth:`ExpectationEngine.compile`. The public methods validate
    their inputs and update :attr:`usage`; subclasses implement the private hooks
    ``_expectation`` and ``_value_and_gradient`` only, so accounting is identical for every
    engine.

    Parameters
    ----------
    parameters : tuple of qiskit.circuit.Parameter
        Column order of the ``values`` arrays.
    shift_counts : numpy.ndarray of shape (num_parameters,)
        For each parameter column, the number of gate occurrences whose angle depends on it
        (the gates a parameter-shift gradient would have to shift).
    n_outputs : int or None, default=None
        ``None`` for a single observable; the number ``K`` of observables for a sequence.
    n_bases : int, default=1
        For a sequence, the number of qubit-wise-commuting measurement groups of the union of
        all observables' Pauli terms. Ignored (kept at 1) for a single observable.

    Attributes
    ----------
    parameters : tuple of qiskit.circuit.Parameter
        Column order of the ``values`` arrays.
    usage : ResourceUsage
        Running total of the resources this object has consumed.
    n_outputs : int or None
        ``None`` for a single observable, ``K`` for a sequence of ``K`` observables (even 1).
        With a sequence, every result gains an output axis of length ``K``: ``expectation``
        returns ``(n, K)``, ``value_and_gradient`` returns ``(n, K)`` and ``(n, K, len(wrt))``,
        and ``value_and_weighted_gradient`` takes row weights of shape ``(n, K)``, returns values
        ``(n, K)`` and the gradient ``sum_i sum_k c_ik d<O_k>_i/d theta`` of shape
        ``(len(wrt),)``.
    n_bases : int
        Measurement bases charged per circuit execution: 1 for a single observable (no basis
        counting is done), the number of qubit-wise-commuting groups for a sequence.

    Examples
    --------
    >>> import numpy as np
    >>> from qiskit.circuit import Parameter, QuantumCircuit
    >>> from qiskit.quantum_info import SparsePauliOp
    >>> from qascade.execution import StatevectorEngine
    >>> qc = QuantumCircuit(1)
    >>> _ = qc.ry(Parameter('theta'), 0)
    >>> compiled = StatevectorEngine().compile(qc, SparsePauliOp('Z'))
    >>> isinstance(compiled, CompiledCircuit), compiled.num_parameters, compiled.n_outputs
    (True, 1, None)
    """

    def __init__(
        self,
        parameters: tuple[Parameter, ...],
        shift_counts: NDArray[np.int64],
        n_outputs: int | None = None,
        n_bases: int = 1,
    ) -> None:
        self.parameters: tuple[Parameter, ...] = tuple(parameters)
        self.n_outputs = n_outputs
        self.n_bases = int(n_bases) if n_outputs is not None else 1
        self.usage = ResourceUsage()
        self._shift_counts = np.asarray(shift_counts, dtype=np.int64)
        if self._shift_counts.shape != (len(self.parameters),):
            raise ValueError("shift_counts must have one entry per parameter.")

    @property
    def num_parameters(self) -> int:
        """Number of parameter columns expected in ``values``.

        Examples
        --------
        >>> import numpy as np
        >>> from qiskit.circuit import Parameter, QuantumCircuit
        >>> from qiskit.quantum_info import SparsePauliOp
        >>> from qascade.execution import StatevectorEngine
        >>> qc = QuantumCircuit(1)
        >>> _ = qc.ry(Parameter('theta'), 0)
        >>> compiled = StatevectorEngine().compile(qc, SparsePauliOp('Z'))
        >>> compiled.num_parameters
        1
        """
        return len(self.parameters)

    @property
    @abstractmethod
    def supports_gradient(self) -> bool:
        """Whether :meth:`value_and_gradient` is available for this circuit.

        Examples
        --------
        >>> import numpy as np
        >>> from qiskit.circuit import Parameter, QuantumCircuit
        >>> from qiskit.quantum_info import SparsePauliOp
        >>> from qascade.execution import StatevectorEngine
        >>> qc = QuantumCircuit(1)
        >>> _ = qc.ry(Parameter('theta'), 0)
        >>> compiled = StatevectorEngine().compile(qc, SparsePauliOp('Z'))
        >>> compiled.supports_gradient
        True
        """

    def expectation(self, values: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the expectation value of the observable for a batch of parameter sets.

        Parameters
        ----------
        values : array-like of shape (n, num_parameters)
            One parameter set per row, columns ordered as :attr:`parameters`.

        Returns
        -------
        numpy.ndarray of shape (n,) or (n, K)
            The expectation values; ``(n, K)`` when compiled with a sequence of ``K``
            observables.

        Raises
        ------
        ValueError
            If ``values`` has the wrong shape or contains non-finite entries.

        Examples
        --------
        >>> import numpy as np
        >>> from qiskit.circuit import Parameter, QuantumCircuit
        >>> from qiskit.quantum_info import SparsePauliOp
        >>> from qascade.execution import StatevectorEngine
        >>> qc = QuantumCircuit(1)
        >>> _ = qc.ry(Parameter('theta'), 0)
        >>> compiled = StatevectorEngine().compile(qc, SparsePauliOp('Z'))
        >>> compiled.expectation(np.array([[np.pi / 3]])).round(6).tolist()
        [0.5]
        """
        return self._expectation_with_usage(values)[0]

    def execution_cost(
        self, n_rows: int, *, gradient: bool = False, wrt: Sequence[int] | None = None
    ) -> int:
        """Circuit executions a call on ``n_rows`` rows would add to ``usage``, without running it.

        The count is deterministic and identical for every engine: ``n_rows`` for
        :meth:`expectation`, and ``n_rows * (1 + 2 * G)`` for :meth:`value_and_gradient` and
        :meth:`value_and_weighted_gradient`, where ``G`` is the number of gate occurrences
        depending on a parameter in ``wrt`` (all parameters when ``wrt`` is ``None``). With a
        sequence of observables every count is multiplied by :attr:`n_bases` (the number of
        qubit-wise-commuting measurement groups), not by the number of observables; a single
        observable is never multiplied.

        Parameters
        ----------
        n_rows : int
            Number of parameter sets in the call.
        gradient : bool, default=False
            Whether the call is a (weighted) gradient call.
        wrt : sequence of int, optional
            The differentiated columns; ignored unless ``gradient``.

        Returns
        -------
        int
            The increment of ``usage.circuit_executions`` that the call would produce.

        Examples
        --------
        >>> import numpy as np
        >>> from qiskit.circuit import Parameter, QuantumCircuit
        >>> from qiskit.quantum_info import SparsePauliOp
        >>> from qascade.execution import StatevectorEngine
        >>> qc = QuantumCircuit(1)
        >>> _ = qc.ry(Parameter('theta'), 0)
        >>> compiled = StatevectorEngine().compile(qc, SparsePauliOp('Z'))
        >>> compiled.execution_cost(4)
        4
        >>> compiled.execution_cost(4, gradient=True)
        12
        """
        n = int(n_rows)
        if n <= 0:
            return 0
        if not gradient:
            return n * self.n_bases
        columns = range(self.num_parameters) if wrt is None else self._check_wrt(wrt)
        shifted = int(self._shift_counts[list(columns)].sum()) if len(columns) else 0
        return n * (1 + 2 * shifted) * self.n_bases

    def _expectation_with_usage(
        self, values: ArrayLike
    ) -> tuple[NDArray[np.float64], ResourceUsage]:
        """Run :meth:`expectation` and also return what this call alone consumed.

        Reading ``usage`` before and after a call would mix in other threads' work, so callers
        that attribute usage per call use this instead.
        """
        x = self._check_values(values)
        n = x.shape[0]
        if n == 0:
            return np.zeros(self._out_shape(0), dtype=np.float64), ResourceUsage()
        out = np.asarray(self._expectation(x), dtype=np.float64)
        used = ResourceUsage(
            expectation_evaluations=n * self._outputs, circuit_executions=self.execution_cost(n)
        )
        with _USAGE_LOCK:
            self.usage += used
        return out, used

    @property
    def _outputs(self) -> int:
        """Number of observables, 1 for a single one."""
        return 1 if self.n_outputs is None else self.n_outputs

    def _out_shape(self, n: int) -> tuple[int, ...]:
        return (n,) if self.n_outputs is None else (n, self.n_outputs)

    def value_and_gradient(
        self, values: ArrayLike, wrt: Sequence[int]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate expectation values and their gradients for a batch of parameter sets.

        Parameters
        ----------
        values : array-like of shape (n, num_parameters)
            One parameter set per row, columns ordered as :attr:`parameters`.
        wrt : sequence of int
            The parameter columns to differentiate with respect to, without repeats. The
            gradient columns follow this order.

        Returns
        -------
        values : numpy.ndarray of shape (n,) or (n, K)
            The expectation values (``(n, K)`` with a sequence of ``K`` observables).
        gradient : numpy.ndarray of shape (n, len(wrt)) or (n, K, len(wrt))
            ``gradient[i, k]`` is the derivative of the expectation value of row ``i`` with
            respect to parameter column ``wrt[k]``; with a sequence of observables
            ``gradient[i, j, k]`` is the derivative of observable ``j``.

        Raises
        ------
        NotSupportedError
            If the circuit contains a gate for which this engine cannot compute gradients.
        ValueError
            If ``values`` or ``wrt`` is invalid.

        Notes
        -----
        On ``n`` samples this adds ``n`` to ``usage.expectation_evaluations`` and to
        ``usage.gradient_evaluations``, and ``n * (1 + 2 * G)`` to ``usage.circuit_executions``,
        where ``G`` is the number of gate occurrences whose angle depends on a parameter in
        ``wrt``. With a sequence of ``K`` observables the first two grow to ``n * K`` and the
        executions are multiplied by :attr:`n_bases`.

        Examples
        --------
        >>> import numpy as np
        >>> from qiskit.circuit import Parameter, QuantumCircuit
        >>> from qiskit.quantum_info import SparsePauliOp
        >>> from qascade.execution import StatevectorEngine
        >>> qc = QuantumCircuit(1)
        >>> _ = qc.ry(Parameter('theta'), 0)
        >>> compiled = StatevectorEngine().compile(qc, SparsePauliOp('Z'))
        >>> value, grad = compiled.value_and_gradient(np.array([[np.pi / 3]]), wrt=[0])
        >>> value.round(6).tolist(), grad.round(6).tolist()
        ([0.5], [[-0.866025]])
        """
        return self._gradient_call(values, wrt, None)

    def value_and_weighted_gradient(
        self,
        values: ArrayLike,
        wrt: Sequence[int],
        row_weights: Callable[[NDArray[np.float64]], ArrayLike],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate expectation values and a weighted sum of their gradients.

        Training needs ``sum_i c_i d<O>_i/dw`` with row weights ``c_i`` that depend on the
        expectation values themselves (the loss residuals), not the full per-row Jacobian. This
        method returns ``(out, row_weights(out) @ jacobian)``; an engine may compute the
        weighted sum without ever forming the Jacobian. The statevector engine, for example,
        replaces the rows by the eigenvectors of ``sum_i c_i |psi_i><psi_i|`` when the rows
        differ only before the first trainable gate.

        With a sequence of ``K`` observables the weights have one column per observable and the
        result is ``sum_i sum_k c_ik d<O_k>_i/dw``.

        Parameters
        ----------
        values : array-like of shape (n, num_parameters)
            One parameter set per row, columns ordered as :attr:`parameters`.
        wrt : sequence of int
            The parameter columns to differentiate with respect to, without repeats.
        row_weights : callable
            Maps the expectation values, an array of shape ``(n,)`` (``(n, K)`` with a sequence
            of observables), to the row weights ``c`` of the same shape.

        Returns
        -------
        values : numpy.ndarray of shape (n,) or (n, K)
            The expectation values.
        gradient : numpy.ndarray of shape (len(wrt),)
            ``sum_i c_i * d<O>_i / d(parameter wrt[k])`` in the order of ``wrt`` (also summed
            over the observables when there are several).

        Raises
        ------
        NotSupportedError
            If the circuit contains a gate for which this engine cannot compute gradients.
        ValueError
            If ``values`` or ``wrt`` is invalid, or ``row_weights`` returns the wrong shape.

        Notes
        -----
        Usage is counted exactly as for :meth:`value_and_gradient` with the same ``values`` and
        ``wrt``: any shortcut is a simulation detail, and the hardware-equivalent cost of the
        per-row gradients is unchanged.

        Examples
        --------
        >>> import numpy as np
        >>> from qiskit.circuit import Parameter, QuantumCircuit
        >>> from qiskit.quantum_info import SparsePauliOp
        >>> from qascade.execution import StatevectorEngine
        >>> qc = QuantumCircuit(1)
        >>> _ = qc.ry(Parameter('theta'), 0)
        >>> compiled = StatevectorEngine().compile(qc, SparsePauliOp('Z'))
        >>> _, grad = compiled.value_and_weighted_gradient(
        ...     np.array([[np.pi / 3]]), wrt=[0], row_weights=lambda v: v
        ... )
        >>> grad.round(6).tolist()
        [-0.433013]
        """
        return self._gradient_call(values, wrt, row_weights)

    def _gradient_call(
        self,
        values: ArrayLike,
        wrt: Sequence[int],
        row_weights: Callable[[NDArray[np.float64]], ArrayLike] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Shared body of the gradient entry points; ``row_weights=None`` returns the Jacobian."""
        x = self._check_values(values)
        columns = self._check_wrt(wrt)
        if not self.supports_gradient:
            raise NotSupportedError(self._gradient_unsupported_message())
        n = x.shape[0]
        if n == 0:
            if row_weights is not None:
                shape: tuple[int, ...] = (len(columns),)
            elif self.n_outputs is None:
                shape = (0, len(columns))
            else:
                shape = (0, self.n_outputs, len(columns))
            return np.zeros(self._out_shape(0)), np.zeros(shape, dtype=np.float64)
        if row_weights is None:
            value, gradient = self._value_and_gradient(x, columns)
        else:
            value, gradient = self._value_and_weighted_gradient(x, columns, row_weights)
        value = np.asarray(value, dtype=np.float64)
        gradient = np.asarray(gradient, dtype=np.float64)
        used = ResourceUsage(
            expectation_evaluations=n * self._outputs,
            gradient_evaluations=n * self._outputs,
            circuit_executions=self.execution_cost(n, gradient=True, wrt=columns),
        )
        with _USAGE_LOCK:
            self.usage += used
        return value, gradient

    @abstractmethod
    def _expectation(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute expectation values for validated ``values`` of shape (n, P), n >= 1.

        Shape (n,), or (n, K) when ``n_outputs`` is not None.
        """

    @abstractmethod
    def _value_and_gradient(
        self, values: NDArray[np.float64], wrt: tuple[int, ...]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Values and gradients for validated inputs, n >= 1.

        Shapes (n,) and (n, G), or (n, K) and (n, K, G) when ``n_outputs`` is not None.
        """

    def _value_and_weighted_gradient(
        self,
        values: NDArray[np.float64],
        wrt: tuple[int, ...],
        row_weights: Callable[[NDArray[np.float64]], ArrayLike],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Weighted gradient for validated inputs, n >= 1; engines may override.

        The default computes the full Jacobian with :meth:`_value_and_gradient`.
        """
        value, jacobian = self._value_and_gradient(values, wrt)
        weights = self._check_row_weights(row_weights, value)
        jacobian = np.asarray(jacobian, dtype=np.float64)
        if self.n_outputs is not None:
            return value, np.einsum("nk,nkg->g", weights, jacobian)
        return value, weights @ jacobian

    @staticmethod
    def _check_row_weights(
        row_weights: Callable[[NDArray[np.float64]], ArrayLike], value: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Call ``row_weights`` on the expectation values and validate its result."""
        value = np.asarray(value, dtype=np.float64)
        weights = np.asarray(row_weights(value), dtype=np.float64)
        if weights.shape != value.shape:
            raise ValueError(
                f"row_weights must return an array of shape {value.shape}; got {weights.shape}."
            )
        return weights

    def _gradient_unsupported_message(self) -> str:
        return (
            f"{type(self).__name__} cannot compute gradients for this circuit; "
            "use optimizer='spsa'."
        )

    def _check_values(self, values: ArrayLike) -> NDArray[np.float64]:
        try:
            x = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"values must be a real numeric array: {exc}") from exc
        if x.ndim != 2 or x.shape[1] != self.num_parameters:
            raise ValueError(
                f"values must have shape (n, {self.num_parameters}) with one column per "
                f"parameter in `parameters`; got shape {x.shape}. For a single parameter set "
                "use values.reshape(1, -1)."
            )
        if not np.all(np.isfinite(x)):
            raise ValueError("values contains NaN or infinite entries.")
        return x

    def _check_wrt(self, wrt: Sequence[int]) -> tuple[int, ...]:
        if isinstance(wrt, (str, bytes)) or not isinstance(wrt, (Sequence, np.ndarray)):
            raise TypeError(
                f"wrt must be a sequence of integer column indices; got {type(wrt).__name__}."
            )
        columns: list[int] = []
        for item in wrt:
            if isinstance(item, bool):
                raise TypeError("wrt must contain integer column indices, not booleans.")
            try:
                index = operator.index(item)
            except TypeError as exc:
                raise TypeError(f"wrt must contain integer column indices; got {item!r}.") from exc
            if not 0 <= index < self.num_parameters:
                raise ValueError(
                    f"wrt index {index} is out of range for {self.num_parameters} parameters."
                )
            columns.append(index)
        if len(set(columns)) != len(columns):
            raise ValueError(f"wrt contains repeated columns: {columns}.")
        return tuple(columns)


class ExpectationEngine(ABC):
    """Turns a circuit and an observable into a :class:`CompiledCircuit`.

    Subclasses are :class:`~qascade.execution.StatevectorEngine` (built-in exact simulator)
    and :class:`~qascade.execution.PrimitiveEngine` (any Qiskit ``BaseEstimatorV2``).

    Examples
    --------
    >>> from qascade.execution import StatevectorEngine
    >>> isinstance(StatevectorEngine(), ExpectationEngine)
    True
    """

    @property
    @abstractmethod
    def exact(self) -> bool:
        """True when results carry no sampling or device noise.

        Examples
        --------
        >>> from qascade.execution import StatevectorEngine
        >>> StatevectorEngine().exact
        True
        """

    @abstractmethod
    def compile(
        self,
        circuit: QuantumCircuit,
        observable: SparsePauliOp | Sequence[SparsePauliOp],
        parameters: Sequence[Parameter] | None = None,
    ) -> CompiledCircuit:
        """Prepare a circuit and an observable (or several) for repeated evaluation.

        Parameters
        ----------
        circuit : qiskit.QuantumCircuit
            The parameterised circuit, acting on the all-zero state.
        observable : SparsePauliOp or list/tuple of SparsePauliOp
            A Hermitian observable on the same number of qubits, or a non-empty list or tuple
            of them. A sequence gives a compiled circuit with ``n_outputs = K`` whose results
            carry an output axis (see :class:`CompiledCircuit`).
        parameters : sequence of qiskit.circuit.Parameter, optional
            Column order of the ``values`` arrays. Must contain every parameter of the circuit
            (extra parameters are allowed and have zero gradient). Defaults to
            ``tuple(circuit.parameters)``.

        Returns
        -------
        CompiledCircuit
            The compiled object.

        Examples
        --------
        >>> import numpy as np
        >>> from qiskit.circuit import Parameter, QuantumCircuit
        >>> from qiskit.quantum_info import SparsePauliOp
        >>> from qascade.execution import StatevectorEngine
        >>> qc = QuantumCircuit(1)
        >>> _ = qc.ry(Parameter('theta'), 0)
        >>> compiled = StatevectorEngine().compile(qc, SparsePauliOp('Z'))
        >>> type(compiled).__name__
        'StatevectorCompiledCircuit'
        """


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer; got {value!r}.")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be a positive integer; got {value!r}.") from exc
    if result < 1:
        raise ValueError(f"{name} must be a positive integer; got {result}.")
    return result
