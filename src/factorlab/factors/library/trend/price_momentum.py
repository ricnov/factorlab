from __future__ import annotations
import pandas as pd
import numpy as np
from factorlab.factors.library.trend.base import TrendFactor
from factorlab.features.transforms.returns import LogReturn


class PriceMomentum(TrendFactor):
    """
    Computes the price momentum trend factor, optionally skipping the most recent `skip_lags` periods
    (e.g., Jegadeesh & Titman 12-1 momentum).
    """
    def __init__(self,
                 input_col: str = 'close',
                 skip_lags: int = 0,
                 **kwargs):
        if int(skip_lags) < 0:
            raise ValueError("skip_lags must be >= 0.")
        super().__init__(input_col=input_col, **kwargs)
        if int(skip_lags) >= int(self.window_size):
            raise ValueError(f"skip_lags ({skip_lags}) must be strictly less than window_size ({self.window_size}).")
        self.name = 'PriceMomentum'
        self.description = 'Measures price momentum over a rolling window.'
        self.input_col = input_col
        self.skip_lags = int(skip_lags)

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the price momentum signal.
        """
        eff_horizon = int(self.window_size) - self.skip_lags
        ret_df = LogReturn(lags=eff_horizon, input_col=self.input_col).compute(df[[self.input_col]])
        ret_s = ret_df['ret']
        if self.skip_lags > 0:
            s_sorted = ret_s.sort_index()
            if isinstance(s_sorted.index, pd.MultiIndex):
                ret_s = s_sorted.groupby(level=1).shift(self.skip_lags).reindex(df.index)
            else:
                ret_s = s_sorted.shift(self.skip_lags).reindex(df.index)
        trend_s = ret_s / np.sqrt(float(eff_horizon))
        return trend_s.to_frame('trend')
