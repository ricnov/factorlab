from __future__ import annotations
import numpy as np
import pandas as pd

from factorlab.factors.library.reversal.base import ReversalFactor
from factorlab.features.residuals import Residuals


class IdiosyncraticDeviation(ReversalFactor):
    """
    Computes the idiosyncratic deviation reversal factor from cumulative log-wealth residuals.
    """
    def __init__(self,
                 return_col: str = 'ret',
                 factor_col: str = 'market',
                 mkt_ret_col: str | None = None,
                 ret_type: str = 'simple',
                 vwap=False,
                 **kwargs):
        if ret_type not in {'simple', 'log'}:
            raise ValueError("ret_type must be 'simple' or 'log'.")
        super().__init__(vwap=vwap, **kwargs)
        self.name = 'IdiosyncraticDeviation'
        self.description = 'Idiosyncratic Deviation reversal factor.'
        self.return_col = return_col
        self.factor_col = mkt_ret_col if mkt_ret_col is not None else factor_col
        self.ret_type = ret_type

    @property
    def inputs(self):
        return [self.return_col, self.factor_col]

    def _compute_reversal(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the idiosyncratic deviation reversal factor.
        """
        ret = df[[self.return_col, self.factor_col]].sort_index().astype("float64").copy()
        if self.ret_type == 'simple':
            ret = np.log1p(ret.clip(lower=-1.0 + 1e-12))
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
