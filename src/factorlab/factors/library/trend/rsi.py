from __future__ import annotations
import pandas as pd
from factorlab.factors.library.trend.base import TrendFactor
from factorlab.features.transforms.returns import LogReturn
from factorlab.features.transforms.smoothing import WindowSmoother
from factorlab.core.utils.utils import to_dataframe


class RSI(TrendFactor):
    """
    Computes the RSI indicator.
    """
    def __init__(self,
                 input_col: str = 'close',
                 central_tendency: str = 'mean',
                 signal: bool = True,
                 scale: bool = False,
                 **kwargs):
        """
        Constructor.

        Parameters
        ----------
        central_tendency: str, {'mean', 'median'}, default 'mean'
            Central tendency measure for smoothing.
        signal: bool, default True
            Converts RSI to a signal between -1 and 1.
            Typically, RSI is normalized to between 0 and 100.
        """
        super().__init__(scale=scale, **kwargs)
        self.name = 'RSI'
        self.description = 'RSI (Relative Strength Index) indicator.'
        self.input_col = input_col
        self.central_tendency = central_tendency
        self.signal = signal

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the RSI indicator.
        """
        import numpy as np

        price_transform = LogReturn(input_col=self.input_col, lags=1, output_col='_rsi_ret')
        ret_s = price_transform.compute(df[[self.input_col]])['_rsi_ret']

        up = ret_s.clip(lower=0.0).to_frame('up')
        down = (-ret_s.clip(upper=0.0)).to_frame('down')

        rs_up = WindowSmoother(input_cols='up',
                               output_cols='up_sm',
                               window_type=self.window_type,
                               window_size=self.window_size,
                               central_tendency=self.central_tendency).compute(up)['up_sm']
        rs_down = WindowSmoother(input_cols='down',
                                 output_cols='down_sm',
                                 window_type=self.window_type,
                                 window_size=self.window_size,
                                 central_tendency=self.central_tendency).compute(down)['down_sm']

        both_na = rs_up.isna() | rs_down.isna()
        both_zero = (~both_na) & (rs_up == 0.0) & (rs_down == 0.0)
        down_zero = (~both_na) & (~both_zero) & (rs_down == 0.0)

        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = rs_up / rs_down.replace(0.0, np.nan)
            rsi = 100.0 - (100.0 / (1.0 + ratio))

        rsi = rsi.where(~down_zero, 100.0).where(~both_zero, 50.0).where(~both_na, np.nan)

        if self.signal:
            rsi = (rsi - 50.0) / 50.0

        return to_dataframe(rsi, name='trend')[['trend']]
