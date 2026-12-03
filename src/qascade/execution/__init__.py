"""Execution engines: expectation values and gradients of parameterised circuits.

Four engines share one interface (:class:`ExpectationEngine` -> :class:`CompiledCircuit`):

- :class:`StatevectorEngine`, a built-in exact NumPy simulator with adjoint gradients,
- :class:`PrimitiveEngine`, any Qiskit ``BaseEstimatorV2`` with batched parameter shift,
- :class:`PennyLaneEngine`, any PennyLane device (needs ``pip install qascade[pennylane]``), and
- :class:`CirqEngine`, any Cirq simulator (needs ``pip install qascade[cirq]``).

The last two convert the circuit at the engine boundary and import their framework only when
used, so ``import qascade`` never needs PennyLane or Cirq.

Both count resources in the same hardware-equivalent unit (:class:`ResourceUsage`).
"""

from __future__ import annotations

from qiskit.primitives import BaseEstimatorV2

from qascade._typing import PassManagerLike
from qascade.execution._base import CompiledCircuit, ExpectationEngine, ResourceUsage
from qascade.execution._cirq import CirqEngine
from qascade.execution._pennylane import PennyLaneEngine
from qascade.execution._primitive import PrimitiveEngine, clear_transpile_cache
from qascade.execution._statevector import StatevectorEngine

__all__ = [
    "CirqEngine",
    "CompiledCircuit",
    "ExpectationEngine",
    "PennyLaneEngine",
    "PrimitiveEngine",
    "ResourceUsage",
    "StatevectorEngine",
    "clear_transpile_cache",
    "resolve_engine",
]


def resolve_engine(
    estimator: BaseEstimatorV2 | ExpectationEngine | None,
    pass_manager: PassManagerLike | None = None,
    precision: float | None = None,
) -> ExpectationEngine:
    """Turn a user's ``estimator`` argument into an execution engine.

    Parameters
    ----------
    estimator : None, qiskit.primitives.BaseEstimatorV2 or ExpectationEngine
        ``None`` gives a new :class:`StatevectorEngine`; an Estimator V2 primitive is wrapped
        in a :class:`PrimitiveEngine`; an :class:`ExpectationEngine` is returned unchanged.
    pass_manager : object with a ``run(circuit)`` method, optional
        Passed to :class:`PrimitiveEngine`. Only valid together with an Estimator primitive.
    precision : float, optional
        Passed to :class:`PrimitiveEngine`. Only valid together with an Estimator primitive.

    Returns
    -------
    ExpectationEngine
        The engine to use.

    Raises
    ------
    TypeError
        If ``estimator`` is none of the accepted types.
    ValueError
        If ``pass_manager`` or ``precision`` is given without an Estimator primitive.

    Examples
    --------
    >>> resolve_engine(None)
    StatevectorEngine(max_qubits=20, max_batch_size=None)
    >>> from qiskit.primitives import StatevectorEstimator
    >>> type(resolve_engine(StatevectorEstimator(), precision=0.01)).__name__
    'PrimitiveEngine'
    """
    if isinstance(estimator, BaseEstimatorV2):
        return PrimitiveEngine(estimator, pass_manager=pass_manager, precision=precision)
    if estimator is None or isinstance(estimator, ExpectationEngine):
        extra = [
            name
            for name, value in (("pass_manager", pass_manager), ("precision", precision))
            if value is not None
        ]
        if extra:
            what = "estimator=None" if estimator is None else "an ExpectationEngine"
            raise ValueError(
                f"{' and '.join(extra)} only apply to a Qiskit Estimator primitive, but "
                f"{what} was given. Pass an Estimator V2 (e.g. "
                "qiskit_aer.primitives.EstimatorV2()), or configure the engine directly."
            )
        return StatevectorEngine() if estimator is None else estimator
    raise TypeError(
        "estimator must be None (built-in exact simulator), a Qiskit Estimator V2 primitive "
        "(qiskit.primitives.BaseEstimatorV2, e.g. StatevectorEstimator, "
        "qiskit_aer.primitives.EstimatorV2 or an IBM Runtime EstimatorV2) or a "
        f"qascade.execution.ExpectationEngine; got {type(estimator).__name__}. Version 1 "
        "Estimator primitives are not supported."
    )
