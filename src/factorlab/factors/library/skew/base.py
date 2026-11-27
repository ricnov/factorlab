"""Auto-installed by apply_factorlab_upgrades.py from p0_factor_and_cost_patches.py."""

from abc import ABC, abstractmethod
from typing import List, Union

import pandas as pd

from factorlab.core.utils.utils import grouped, maybe_droplevel, to_dataframe
from factorlab.factors.base import Factor


class SkewFactor(Factor, ABC):
    """Fixed SkewFactor base class with safe SingleIndex & MultiIndex smoothing."""

    def __init__(
        self,
        return_col: str = "ret",
        sign_flip: bool = False,
        window_type: str = "rolling",
        window_size: int = 30,
        smooth: bool = False,
        central_tendency: str = "mean",
        smoothing_method: str = "ewm",
        smoothing_window: int = 5,
        **kwargs,
    ):
        super().__init__(name=self.__class__.__name__, description="Base class for skew factors.", category="Skew")
        self.return_col = return_col
        self.sign_flip = sign_flip
        self.window_type = window_type
        self.window_size = window_size
        self.smooth = smooth
        self.central_tendency = central_tendency
        self.smoothing_method = smoothing_method
        self.smoothing_window = smoothing_window
        self.kwargs = kwargs

    @property
    def inputs(self) -> List[str]:
        return [self.return_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "SkewFactor":
        self.validate_inputs(to_dataframe(X))
        self._is_fitted = True
        return self

    @abstractmethod
    def _compute_skew(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def _generate_name(self) -> str:
        parts = [self.name, str(self.window_size)]
        if self.smooth:
            parts.append(f"smooth_{self.smoothing_method}_{self.smoothing_window}_{self.central_tendency}")
        return "_".join(parts)

    def _smooth_1d(self, s: pd.Series) -> pd.Series:
        if self.smoothing_method == "ewm":
            return s.ewm(span=self.smoothing_window).mean()
        win = s.rolling(window=self.smoothing_window)
        return win.median() if self.central_tendency == "median" else win.mean()

    def _apply_smoothing(self, skew_series: pd.Series) -> pd.Series:
        s_sorted = skew_series.sort_index()
        if isinstance(s_sorted.index, pd.MultiIndex):
            return s_sorted.groupby(level=1, group_keys=False).apply(self._smooth_1d)
        return self._smooth_1d(s_sorted)

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform().")
        df = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df)
        df_s = df.sort_index()
        skew_df = self._compute_skew(df_s)
        skew_series = skew_df.iloc[:, -1] if isinstance(skew_df, pd.DataFrame) else skew_df
        if self.smooth:
            skew_series = self._apply_smoothing(skew_series)
        if self.sign_flip:
            skew_series = -skew_series
        df[self._generate_name()] = skew_series.reindex(df.index)
        return df

