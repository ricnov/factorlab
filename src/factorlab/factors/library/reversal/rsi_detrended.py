from __future__ import annotations
import pandas as pd

from factorlab.factors.library.reversal.base import ReversalFactor
from factorlab.factors.library.trend import RSI
from factorlab.features.residuals import Residuals


class RSIDetrended(ReversalFactor):
    """
    Computes the detrended RSI reversal factor.

    Parameters
    ----------
    short_window : int, default 14
        The short window size for RSI calculation.
    long_window : int, default 28
        The long window size for RSI calculation.
    """
    def __init__(self,
                 short_window: int = 7,
                 long_window: int = 30,
                 vwap=False,
                 log=False,
                 scale=False,
                 **kwargs):
        super().__init__(vwap=vwap, log=log, scale=scale, **kwargs)
        self.name = 'DetrendedRSI'
        self.description = 'Detrended RSI reversal factor.'
        self.short_window = short_window
        self.long_window = long_window

    def _compute_reversal(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the detrended RSI reversal factor.
        """
        rsi_win = self.window_type if self.window_type in ('rolling', 'ewm', 'expanding') else 'ewm'
        rsi_short = RSI(input_col=self.input_col,
                        window_type=rsi_win,
                        window_size=self.short_window,
                        central_tendency=self.central_tendency).compute(df).iloc[:, -1].rename('rsi_short')
        rsi_long = RSI(input_col=self.input_col,
                       window_type=rsi_win,
                       window_size=self.long_window,
                       central_tendency=self.central_tendency).compute(df).iloc[:, -1].rename('rsi_long')
        rsi = pd.concat([rsi_short, rsi_long], axis=1)

        ols_win = 'expanding' if self.window_type == 'expanding' else 'rolling'
        resid = Residuals(target_col='rsi_short',
                          feature_col='rsi_long',
                          model='linear',
                          window_type=ols_win,
                          window_size=self.window_size).compute(rsi)

        return resid
