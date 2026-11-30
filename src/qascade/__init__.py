"""Qascade: gradient boosting of small quantum convolutional neural networks."""

from qascade._version import __version__
from qascade.boosting import BoostedQCNNClassifier, BoostedQCNNRegressor
from qascade.learners import CircuitRegressor, QCNNRegressor
from qascade.serialization import load_model, save_model

__all__ = [
    "BoostedQCNNClassifier",
    "BoostedQCNNRegressor",
    "CircuitRegressor",
    "QCNNRegressor",
    "__version__",
    "load_model",
    "save_model",
]
