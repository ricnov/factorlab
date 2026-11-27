"""Auto-installed by apply_factorlab_upgrades.py from core_features_signals_fixed.py."""

from typing import List, Tuple, Union

import pandas as pd

from factorlab.core.base_transform import BaseTransform


class Pipeline:
    """Single-pass fit_transform Pipeline with optional verbosity control."""

    def __init__(self, steps: List[Tuple[str, BaseTransform]], verbose: bool = False):
        if not steps:
            raise ValueError("Pipeline must contain at least one step.")
        for name, transformer in steps:
            if not hasattr(transformer, "fit") or not hasattr(transformer, "transform"):
                raise TypeError(f"Step '{name}' is not a valid transformer (missing fit/transform).")
        self.steps = steps
        self.verbose = verbose

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "Pipeline":
        Xt = X.copy(deep=True)
        n = len(self.steps)
        for i, (name, transformer) in enumerate(self.steps):
            if self.verbose:
                print(f"Pipeline: Fitting step {i + 1}/{n}: {name} ({transformer.__class__.__name__})")
            transformer.fit(Xt, y)
            if i < n - 1:
                Xt = transformer.transform(Xt)
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        Xt = X.copy(deep=True)
        for _, transformer in self.steps:
            Xt = transformer.transform(Xt)
        return Xt

    def fit_transform(self, X: Union[pd.Series, pd.DataFrame], y=None) -> pd.DataFrame:
        Xt = X.copy(deep=True)
        n = len(self.steps)
        for i, (name, transformer) in enumerate(self.steps):
            if self.verbose:
                print(f"Pipeline: Fit-transform step {i + 1}/{n}: {name} ({transformer.__class__.__name__})")
            Xt = transformer.fit(Xt, y).transform(Xt)
        return Xt

