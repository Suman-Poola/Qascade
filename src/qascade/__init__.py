"""Qascade: gradient boosting of small quantum convolutional neural networks."""

import logging

from qascade._version import __version__
from qascade.boosting import QNNBoostClassifier, QNNBoostRegressor
from qascade.exceptions import BudgetExceededError, NotSupportedError, QascadeError
from qascade.learners import CircuitRegressor, QNNRegressor
from qascade.serialization import load_model, save_model

logging.getLogger("qascade").addHandler(logging.NullHandler())

__all__ = [
    "BudgetExceededError",
    "CircuitRegressor",
    "NotSupportedError",
    "QNNBoostClassifier",
    "QNNBoostRegressor",
    "QNNRegressor",
    "QascadeError",
    "__version__",
    "load_model",
    "save_model",
]
