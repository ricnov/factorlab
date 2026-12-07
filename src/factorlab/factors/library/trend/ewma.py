from __future__ import annotations
import pandas as pd
from factorlab.factors.library.trend.base import TrendFactor
from factorlab.features.transforms.returns import LogReturn


class EWMA(TrendFactor):
    """
    Computes the exponentially weighted moving average (EWMA) trend factor.
    """

    def __init__(self, smooth: bool = True, **kwargs):
        """
        Constructor.

        """
        super().__init__(smooth=smooth, **kwargs)
        self.name = 'EWMA'
        self.description = 'Exponentially Weighted Moving Average of price over a rolling window.'

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the EWMA signal.
        """
        price_transform = LogReturn(input_col=self.input_col, output_col='trend', lags=1)
        trend_df = price_transform.compute(df[[self.input_col]])

        return trend_df[['trend']]

