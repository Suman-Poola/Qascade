"""Structural types for the objects Qascade accepts (private module).

Only the methods Qascade actually calls are described, so any object with those methods
satisfies the type; nothing is checked at run time (parameter validation is unchanged).
"""

from __future__ import annotations

from typing import Any, Protocol

__all__ = ["PassManagerLike", "WeakLearnerLike"]


class WeakLearnerLike(Protocol):
    """A scikit-learn style regressor that can be a boosting stage.

    ``fit`` may also take ``sample_weight``; the boosters pass it only when the signature
    has that parameter.
    """

    def fit(self, X: Any, y: Any, /) -> Any:
        """Fit the regressor and return it."""
        ...

    def predict(self, X: Any, /) -> Any:
        """Predict one value per row of ``X``."""
        ...

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the constructor parameters."""
        ...

    def set_params(self, **params: Any) -> Any:
        """Set constructor parameters and return the estimator."""
        ...


class PassManagerLike(Protocol):
    """Transpilation for an Estimator primitive, such as a Qiskit ``PassManager``."""

    def run(self, circuits: Any, /) -> Any:
        """Transpile a circuit (or a list of circuits) and return the result."""
        ...
