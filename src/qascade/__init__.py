"""Qascade: gradient boosting of small quantum convolutional neural networks."""

import logging

from qascade._version import __version__
from qascade.boosting import QNNBoostClassifier, QNNBoostRegressor
from qascade.learners import CircuitRegressor, QNNRegressor
from qascade.serialization import load_model, save_model

logging.getLogger("qascade").addHandler(logging.NullHandler())

__all__ = [
    "CircuitRegressor",
    "QNNBoostClassifier",
    "QNNBoostRegressor",
    "QNNRegressor",
    "__version__",
    "load_model",
    "save_model",
]
