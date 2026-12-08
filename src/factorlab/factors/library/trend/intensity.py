from __future__ import annotations
import numpy as np
import pandas as pd
from typing import List
from factorlab.factors.library.trend.base import TrendFactor


class Intensity(TrendFactor):
    """
    Computes intraday intensity trend factor.
    """
    def __init__(self,
                 open_col: str = 'open',
                 high_col: str = 'high',
                 low_col: str = 'low',
                 close_col: str = 'close',
                 smooth: bool = True,
                 vwap: bool = False,
                 scale: bool = False,
                 **kwargs):
        """
        Constructor.

        Parameters
        ----------
        smooth: bool, default True
            Whether to apply smoothing to the price series.
        vwap: bool, default False
            Whether to apply VWAP transformation to the price series.

        """
        super().__init__(smooth=smooth, vwap=vwap, scale=scale, **kwargs)
        self.name = 'Intensity'
        self.description = 'Intraday Intensity trend factor.'
        self.open_col = open_col
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col

    @property
    def inputs(self) -> List[str]:
        """
        Required input columns.
        Override in subclasses as needed.
        """
        return [self.open_col, self.high_col, self.low_col, self.close_col]

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute the intraday intensity trend factor.
        """
        df_s = df[[self.open_col, self.high_col, self.low_col, self.close_col]].sort_index().astype("float64")
        valid_bar = (
            df_s[self.open_col].notna()
            & df_s[self.high_col].notna()
            & df_s[self.low_col].notna()
            & df_s[self.close_col].notna()
            & (df_s[self.high_col] >= df_s[self.low_col])
        )
        prev_close = (
            df_s[self.close_col].groupby(level=1).shift(1)
            if isinstance(df_s.index, pd.MultiIndex)
            else df_s[self.close_col].shift(1)
        )
        hilo = df_s[self.high_col] - df_s[self.low_col]
        hicl = (df_s[self.high_col] - prev_close).abs()
        locl = (df_s[self.low_col] - prev_close).abs()
        tr = pd.concat([hilo, hicl, locl], axis=1).max(axis=1, skipna=True).where(valid_bar, np.nan)

        chg = (df_s[self.close_col] - df_s[self.open_col]).where(valid_bar, np.nan)
        trend_s = (chg / tr.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).clip(-1.0, 1.0)
        return trend_s.reindex(df.index).to_frame('trend')
