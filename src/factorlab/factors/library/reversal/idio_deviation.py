from __future__ import annotations
import pandas as pd

from factorlab.factors.library.reversal.base import ReversalFactor
from factorlab.features.residuals import Residuals


class IdiosyncraticDeviation(ReversalFactor):
    """
    Computes the linear deviation reversal factor.
    """
    def __init__(self,
                 return_col: str = 'ret',
                 factor_col: str = 'market',
                 mkt_ret_col: str | None = None,
                 vwap=False,
                 **kwargs):

        super().__init__(vwap=vwap, **kwargs)
        self.name = 'IdiosyncraticDeviation'
        self.description = 'Idiosyncratic Deviation reversal factor.'
        self.return_col = return_col
        self.factor_col = mkt_ret_col if mkt_ret_col is not None else factor_col

    @property
    def inputs(self):
        return [self.return_col, self.factor_col]

    def _compute_reversal(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the idiosyncratic deviation reversal factor.
        """
        ret = df[[self.return_col, self.factor_col]].sort_index().copy()
        if isinstance(ret.index, pd.MultiIndex):
            ret = ret.groupby(level=1).cumsum()
        else:
            ret = ret.cumsum()

        ols_win = 'expanding' if self.window_type == 'expanding' else 'rolling'
        resid = Residuals(target_col=self.return_col,
                          feature_col=self.factor_col,
                          model='linear',
                          window_type=ols_win,
                          window_size=self.window_size).compute(ret)

        return resid.reindex(df.index)
