from __future__ import annotations
import pandas as pd
import numpy as np
from typing import List, Optional

from factorlab.factors.library.trend.base import TrendFactor
from factorlab.features.transforms.smoothing import WindowSmoother
from factorlab.core.utils.utils import to_dataframe


class Stochastic(TrendFactor):
    """
    Computes the stochastic indicator K and D.
    
    Parameters
    ----------
    high_col : str, default 'high'
        Column name for highest price.
    low_col : str, default 'low'
        Column name for lowest price.
    close_col : str, default 'close'
        Column name for closing price.
    stochastic: str, {'k', 'd', 'all'}, default 'd'
        Stochastic to return.
    short_window_size : int, optional, default=None
        Size of the short-term smoothing window.
    long_window_size : int, optional, default=None
        Size of the long-term smoothing window.
    central_tendency: str, {'mean', 'median'}, default 'mean'
        Central tendency measure for smoothing.
    vwap: bool, default False
        Whether to apply VWAP transformation to the price series.
    signal: bool, default True
        Converts stochastic to a signal between -1 and 1.
        Typically, stochastic is normalized to between 0 and 100.
    """
    def __init__(self,
                 high_col: str = 'high',
                 low_col: str = 'low',
                 close_col: str = 'close',
                 stochastic: str = 'd',
                 short_window_size: Optional[int] = None,
                 long_window_size: Optional[int] = None,
                 central_tendency: str = 'mean',
                 vwap: bool = False,
                 log: bool = False,
                 scale: bool = False,
                 signal: bool = True,
                 **kwargs):
        super().__init__(vwap=vwap, log=log, scale=scale, **kwargs)
        
        self.name = 'Stochastic' + stochastic.upper()
        self.description = 'Stochastic (' + stochastic.upper() + ') indicator.'
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col
        self.stochastic = stochastic
        self.short_window_size = short_window_size
        self.long_window_size = long_window_size
        self.central_tendency = central_tendency
        self.signal = signal

    @property
    def inputs(self) -> List[str]:
        return [self.high_col, self.low_col, self.close_col]

    def _compute_both(self, df: pd.DataFrame) -> pd.DataFrame:
        short_w = self.short_window_size if self.short_window_size is not None else max(2, int(np.ceil(np.sqrt(self.window_size))))
        long_w = self.long_window_size if self.long_window_size is not None else self.window_size

        df_s = df[[self.high_col, self.low_col, self.close_col]].sort_index().astype("float64")
        if isinstance(df_s.index, pd.MultiIndex):
            low_min = df_s[self.low_col].groupby(level=1).rolling(long_w).min().droplevel(0)
            high_max = df_s[self.high_col].groupby(level=1).rolling(long_w).max().droplevel(0)
        else:
            low_min = df_s[self.low_col].rolling(long_w).min()
            high_max = df_s[self.high_col].rolling(long_w).max()

        denom = (high_max - low_min).replace(0.0, np.nan)
        k = ((df_s[self.close_col] - low_min) / denom).clip(0.0, 1.0)
        k_df = to_dataframe(k, name='k')

        stoch_df = WindowSmoother(input_cols='k',
                                  output_cols='d',
                                  window_type=self.window_type,
                                  window_size=short_w,
                                  central_tendency=self.central_tendency).compute(k_df)[['k', 'd']]

        if self.signal:
            stoch_df = (stoch_df * 2.0) - 1.0

        return stoch_df.reindex(df.index)

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        stoch_df = self._compute_both(df)
        if self.stochastic in ('k', 'd'):
            trend_df = stoch_df[[self.stochastic]].rename(columns={self.stochastic: 'trend'})
            return trend_df
        elif self.stochastic == 'all':
            return stoch_df[['d']].rename(columns={'d': 'trend'})
        else:
            raise ValueError(f"Invalid stochastic '{self.stochastic}', must be 'k', 'd', or 'all'.")

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.stochastic == 'all':
            stoch_df = self._compute_both(X.copy())
            w_tag = f"_{self.window_size}" if self.window_size else ""
            X[f"StochasticK{w_tag}"] = stoch_df['k'].astype("float64")
            X[f"StochasticD{w_tag}"] = stoch_df['d'].astype("float64")
            return X
        return super()._transform(X)
