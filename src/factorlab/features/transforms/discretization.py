"""Auto-installed by apply_factorlab_upgrades.py from transforms_fixes.py."""

from typing import List, Union

import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform
from factorlab.core.utils.utils import to_dataframe


class Quantize(BaseTransform):
    """Fixed Quantize transform with explicit `inputs` and isolated `output_col` scaling."""

    def __init__(self, input_col: str = "zscore", output_col: str = "quantile", axis: str = "ts", bins: int = 5, window_type: str = "expanding", window_size: int = 30, min_periods: int = 2):
        if bins <= 1: raise ValueError("bins must be greater than 1.")
        if axis not in {"ts", "cs"}: raise ValueError("axis must be 'ts' or 'cs'.")
        if window_type not in {"fixed", "rolling", "expanding"}: raise ValueError("window_type must be 'fixed', 'rolling', or 'expanding'.")
        if int(window_size) < 1 or int(min_periods) < 1: raise ValueError("window_size and min_periods must be >= 1.")
        super().__init__(name="Quantize", description="Quantizes features into discrete bins {1..bins}.")
        self.input_col, self.output_col, self.axis = input_col, output_col, axis
        self.bins, self.window_type, self.window_size, self.min_periods = int(bins), window_type, int(window_size), int(min_periods)

    @property
    def inputs(self) -> List[str]: return [self.input_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "Quantize":
        self.validate_inputs(to_dataframe(X))
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted: raise RuntimeError(f"Transform '{self.name}' must be fitted before transform().")
        df = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df)
        df_s = df.sort_index()
        s = df_s[self.input_col].astype(float)
        if self.axis == "cs":
            if not isinstance(df_s.index, pd.MultiIndex): raise ValueError("axis='cs' requires MultiIndex.")
            pct = s.groupby(level=0).rank(pct=True, method="average")
        else:
            def _ts_rank(x: pd.Series) -> pd.Series:
                if self.window_type == "rolling": return x.rolling(self.window_size, min_periods=self.min_periods).rank(pct=True)
                if self.window_type == "expanding": return x.expanding(min_periods=self.min_periods).rank(pct=True)
                return x.rank(pct=True, method="average")
            pct = s.groupby(level=1, group_keys=False).apply(_ts_rank) if isinstance(df_s.index, pd.MultiIndex) else _ts_rank(s)
        q_vals = np.ceil(pct * self.bins).clip(lower=1.0, upper=float(self.bins)).where(pct.notna(), np.nan)
        df[self.output_col] = q_vals.reindex(df.index)
        return df

