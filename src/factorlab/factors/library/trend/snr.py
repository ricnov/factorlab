from __future__ import annotations
import pandas as pd
import numpy as np

from factorlab.factors.library.trend.base import TrendFactor
from factorlab.features.transforms.returns import Difference
from factorlab.core.utils.utils import maybe_droplevel


class SNR(TrendFactor):
    """
    Computes the signal-to-noise ratio.
    """
    def __init__(self,
                 input_col: str = 'close',
                 scale=False,
                 smooth=False,
                 **kwargs):
        """
        Constructor.

        """
        super().__init__(scale=scale, smooth=smooth, **kwargs)
        self.name = 'SNR'
        self.description = 'Signal-to-noise ratio, measuring trend strength relative to volatility.'
        self.input_col = input_col

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the signal-to-noise ratio.
        """
        df_sub = df[[self.input_col]].sort_index()
        chg = Difference(input_col=self.input_col,
                         output_col='diff',
                         lags=self.window_size).compute(df_sub)[['diff']]

        if isinstance(df_sub.index, pd.MultiIndex):
            abs_roll_chg = df_sub.groupby(level=1).diff().abs().groupby(level=1).rolling(self.window_size).sum()
        else:
            abs_roll_chg = np.abs(df_sub.diff()).rolling(self.window_size).sum()

        abs_roll_chg = maybe_droplevel(abs_roll_chg)[[self.input_col]]
        abs_roll_chg.columns = ['diff']

        trend_s = (chg['diff'] / abs_roll_chg['diff'].replace(0.0, np.nan)).reindex(df.index)
        return trend_s.to_frame('trend')
