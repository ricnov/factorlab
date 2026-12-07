"""
Backwards-compatible re-export of FactorLab V2 supervised learning classes.
"""

from factorlab.learning.supervised_learning import (
    Classification,
    Forecast,
    Regression,
    SPCA,
    SuperviseLearning,
    SupervisedLearning,
    add_lags,
)

__all__ = [
    "SupervisedLearning",
    "SuperviseLearning",
    "Regression",
    "SPCA",
    "Classification",
    "Forecast",
    "add_lags",
]
