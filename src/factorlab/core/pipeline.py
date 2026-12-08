"""Auto-installed by apply_factorlab_upgrades.py from core_features_signals_fixed.py."""

from typing import List, Tuple, Union

import pandas as pd

from factorlab.core.base_transform import BaseTransform


class Pipeline(BaseTransform):
    """Single-pass fit_transform Pipeline with BaseTransform compatibility and target alignment."""

    def __init__(self, steps: List[Tuple[str, BaseTransform]], verbose: bool = False):
        super().__init__(name="Pipeline", description="Sequential transformation pipeline.")
        if not steps:
            raise ValueError("Pipeline must contain at least one step.")
        for name, transformer in steps:
            if not hasattr(transformer, "fit") or not hasattr(transformer, "transform"):
                raise TypeError(f"Step '{name}' is not a valid transformer (missing fit/transform).")
        self.steps = steps
        self.verbose = verbose

    @staticmethod
    def _align_target(y, index: pd.Index):
        if y is not None and hasattr(y, "reindex") and hasattr(y, "index"):
            if not y.index.equals(index):
                return y.reindex(index)
        return y

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "Pipeline":
        Xt = X.copy(deep=True)
        yt = y
        n = len(self.steps)
        for i, (name, transformer) in enumerate(self.steps):
            if self.verbose:
                print(f"Pipeline: Fitting step {i + 1}/{n}: {name} ({transformer.__class__.__name__})")
            yt = self._align_target(yt, Xt.index)
            transformer.fit(Xt, yt)
            if i < n - 1:
                Xt = transformer.transform(Xt)
                yt = self._align_target(yt, Xt.index)
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        Xt = X.copy(deep=True)
        for _, transformer in self.steps:
            Xt = transformer.transform(Xt)
        return Xt

    def fit_transform(self, X: Union[pd.Series, pd.DataFrame], y=None) -> pd.DataFrame:
        Xt = X.copy(deep=True)
        yt = y
        n = len(self.steps)
        for i, (name, transformer) in enumerate(self.steps):
            if self.verbose:
                print(f"Pipeline: Fit-transform step {i + 1}/{n}: {name} ({transformer.__class__.__name__})")
            yt = self._align_target(yt, Xt.index)
            Xt = transformer.fit(Xt, yt).transform(Xt)
            yt = self._align_target(yt, Xt.index)
        self._is_fitted = True
        return Xt
