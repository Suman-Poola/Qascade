"""Exception types raised by Qascade."""

from __future__ import annotations

__all__ = ["BudgetExceededError", "NotSupportedError", "QascadeError"]


class QascadeError(Exception):
    """Base class for all errors raised by Qascade.

    Examples
    --------
    >>> from qascade.exceptions import NotSupportedError, QascadeError
    >>> issubclass(NotSupportedError, QascadeError)
    True
    """


class NotSupportedError(QascadeError):
    """A circuit, gate or option is not supported by the chosen engine or method.

    The message names the offending object and says what to use instead.

    Examples
    --------
    >>> from qascade.exceptions import NotSupportedError, QascadeError
    >>> try:
    ...     raise NotSupportedError("gate 'foo' is not supported by this engine")
    ... except QascadeError as error:
    ...     print(error)
    gate 'foo' is not supported by this engine
    """


class BudgetExceededError(QascadeError):
    """A circuit-execution budget was exhausted before the requested work could finish.

    Examples
    --------
    >>> from qascade.exceptions import BudgetExceededError
    >>> try:
    ...     raise BudgetExceededError("used 100 of 100 circuit executions")
    ... except BudgetExceededError as error:
    ...     print(error)
    used 100 of 100 circuit executions
    """
