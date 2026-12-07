from __future__ import annotations
import pandas as pd

from factorlab.factors.library.reversal.base import ReversalFactor
from factorlab.learning.time_series_analysis import TimeSeriesAnalysis as TSA


class LinearDeviation(ReversalFactor):
    """
    Computes the linear deviation reversal factor.
    """
    def __init__(self, window_type='rolling', **kwargs):
        super().__init__(window_type=window_type, **kwargs)
        self.name = 'LinearDeviation'
        self.description = 'Linear Deviation reversal factor.'

    def _compute_reversal(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the linear deviation reversal factor.
        """
        tsa_win = 'expanding' if self.window_type == 'expanding' else 'rolling'
        resid = TSA(df[[self.input_col]],
                    trend='ct',
                    window_type=tsa_win,
                    window_size=self.window_size).linear_regression(output='resid')

        if isinstance(resid, pd.Series):
            resid = resid.to_frame('reversal')
        else:
            resid.columns = ['reversal']

        return resid
