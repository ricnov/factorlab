from __future__ import annotations
import pandas as pd
import numpy as np

from factorlab.factors.library.trend.base import TrendFactor
from factorlab.features.transforms.returns import Difference


class Divergence(TrendFactor):
    """
    Computes the divergence trend factor.
    """
    def __init__(self,
                 input_col: str = 'close',
                 smooth=True,
                 scale=False,
                 **kwargs):
        """
        Constructor.

        """
        super().__init__(smooth=smooth, scale=scale, **kwargs)
        self.name = 'Divergence'
        self.description = 'Exponentially Weighted Moving Average of sign of price changes over a rolling window.'
        self.input_col = input_col

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the divergence signal.
        """
        price_transform = Difference(input_col=self.input_col, output_col='diff', lags=1)
        diff_s = price_transform.compute(df[[self.input_col]])['diff']
        trend_df = np.sign(diff_s).to_frame('trend')

        return trend_df[['trend']]
