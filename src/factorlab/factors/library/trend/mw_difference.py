from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Optional

from factorlab.factors.library.trend.base import TrendFactor
from factorlab.features.transforms.smoothing import WindowSmoother
from factorlab.core.utils.utils import to_dataframe


class MWDifference(TrendFactor):
    """
    Computes the moving window difference trend factor.
    """
    def __init__(self,
                 input_col: str = 'close',
                 short_window_size: Optional[int] = None,
                 long_window_size: Optional[int] = None,
                 central_tendency: str = 'mean',
                 lags: int = 0,
                 scale: bool = False,
                 smooth: bool = False,
                 **kwargs):
        """
        Constructor.

        Parameters
        ----------
        short_window_size : int, optional, default=None
            Size of the short-term smoothing window.
        long_window_size : int, optional, default=None
            Size of the long-term smoothing window.
        central_tendency: str, {'mean', 'median'}, default 'mean'
            Central tendency measure for smoothing.
        lags: int, default 0
            Number of periods to lag the long-term window.

        """
        super().__init__(scale=scale, smooth=smooth, **kwargs)
        self.name = 'MWDifference'
        self.description = 'Moving Window Difference trend factor.'
        self.input_col = input_col
        self.short_window_size = short_window_size
        self.long_window_size = long_window_size
        self.central_tendency = central_tendency
        self.lags = lags

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the moving window difference trend factor.
        """
        long_w = self.long_window_size if self.long_window_size is not None else self.window_size
        short_w = self.short_window_size if self.short_window_size is not None else int(np.ceil(np.sqrt(long_w)))

        short_window_transform = WindowSmoother(input_cols=self.input_col,
                                                window_type=self.window_type,
                                                window_size=short_w,
                                                central_tendency=self.central_tendency)

        long_window_transform = WindowSmoother(input_cols=self.input_col,
                                               window_type=self.window_type,
                                               window_size=long_w,
                                               central_tendency=self.central_tendency,
                                               lags=self.lags)

        sub = df[[self.input_col]]
        trend_s = short_window_transform.compute(sub).iloc[:, -1] - long_window_transform.compute(sub).iloc[:, -1]
        trend_df = to_dataframe(trend_s, name='trend')

        return trend_df[['trend']]
