"""Batched parameter-shift gradients, shared by the engines that only evaluate expectations.

An engine built on :class:`_ShiftRuleCompiledCircuit` implements one hook, ``_run``: evaluate
a batch of parameter rows. Everything else (the affine chain rule from user parameters to
per-occurrence angles, the shifted parameter sets, the combination into gradients, sequences of
observables) lives here, so the Qiskit primitive engine and the PennyLane and Cirq engines
produce identical gradients from identical expectation values.
"""

from __future__ import annotations

import math
from abc import abstractmethod

import numpy as np
from numpy.typing import NDArray

from qascade.execution._analysis import ROTATION_GATES, CircuitAnalysis
from qascade.execution._base import CompiledCircuit

__all__: list[str] = []

_Float = NDArray[np.float64]
_SHIFT = 0.5 * math.pi


class _ShiftRuleCompiledCircuit(CompiledCircuit):
    """A compiled circuit whose gradients come from the two-term parameter-shift rule.

    Subclasses implement :meth:`_run` and call this ``__init__`` with the circuit analysis.

    When the circuit has a parameter-dependent gate that is not a supported rotation, gradients
    are unavailable and ``_run`` receives the user values unchanged; otherwise it receives one
    internal angle per rotation occurrence (``slope * value + offset``).
    """

    def __init__(self, analysis: CircuitAnalysis, n_outputs: int | None, n_bases: int) -> None:
        super().__init__(analysis.parameters, analysis.shift_counts, n_outputs, n_bases)
        blocker = analysis.gradient_blocker
        self._gradient_reason: str | None = None if blocker is None else blocker.reason
        rotations = analysis.rotations
        self._columns = np.array([r.parameter_index for r in rotations], dtype=np.intp)
        self._slopes = np.array([r.coefficient for r in rotations], dtype=np.float64)
        self._offsets = np.array([r.offset for r in rotations], dtype=np.float64)

    @property
    def supports_gradient(self) -> bool:
        """Whether every parameter-dependent gate is a shift-compatible Pauli rotation."""
        return self._gradient_reason is None

    def _gradient_unsupported_message(self) -> str:
        names = ", ".join(ROTATION_GATES)
        return (
            f"Parameter-shift gradients are not available: {self._gradient_reason}. Use "
            "optimizer='spsa' (gradient-free), or decompose the gate into fixed gates and the "
            f"Pauli rotations {names} with angles a*p + b in a single parameter, e.g. "
            "qiskit.transpile(circuit, basis_gates=['rx', 'ry', 'rz', 'cx'])."
        )

    def _internal(self, values: _Float) -> _Float:
        """Map user values (n, P) to internal per-occurrence angles (n, R)."""
        return values[:, self._columns] * self._slopes + self._offsets

    def _source(self, values: _Float) -> _Float:
        return self._internal(values) if self.supports_gradient else values

    @abstractmethod
    def _run(self, source_rows: _Float) -> _Float:
        """Evaluate the expectation for each row of source values.

        Returns shape (rows,), or (rows, K) with a sequence of observables.
        """

    def _expectation(self, values: _Float) -> _Float:
        return self._run(self._source(values))

    def _value_and_gradient(self, values: _Float, wrt: tuple[int, ...]) -> tuple[_Float, _Float]:
        n = values.shape[0]
        internal = self._internal(values)
        position = {column: k for k, column in enumerate(wrt)}
        shifted = np.array(
            [g for g, column in enumerate(self._columns) if int(column) in position],
            dtype=np.intp,
        )
        num_shifted = shifted.shape[0]
        # Row 0: unshifted; rows 1 + 2k and 2 + 2k: occurrence shifted[k] at +pi/2 and -pi/2.
        sets = np.repeat(internal[:, None, :], 1 + 2 * num_shifted, axis=1)
        k = np.arange(num_shifted)
        sets[:, 1 + 2 * k, shifted] += _SHIFT
        sets[:, 2 + 2 * k, shifted] -= _SHIFT
        flat = sets.reshape(n * (1 + 2 * num_shifted), internal.shape[1])
        if self.n_outputs is not None:
            multi_evs = self._run(flat).reshape(n, 1 + 2 * num_shifted, self.n_outputs)
            chain = np.zeros((num_shifted, len(wrt)), dtype=np.float64)
            for row, g in enumerate(shifted):
                chain[row, position[int(self._columns[g])]] = self._slopes[g]
            half = 0.5 * (multi_evs[:, 1::2] - multi_evs[:, 2::2])  # (n, shifted, K)
            return multi_evs[:, 0], np.einsum("nsk,sg->nkg", half, chain)
        evs = self._run(flat).reshape(n, 1 + 2 * num_shifted)
        derivative = 0.5 * (evs[:, 1::2] - evs[:, 2::2])
        # Chain rule: d<O>/dp_j = sum over occurrences g of p_j of a_g * d<O>/d(theta_g).
        chain = np.zeros((num_shifted, len(wrt)), dtype=np.float64)
        for row, g in enumerate(shifted):
            chain[row, position[int(self._columns[g])]] = self._slopes[g]
        return evs[:, 0], derivative @ chain
