import pandas as pd
import numpy as np
from typing import Optional
from factorlab.core.utils.utils import grouped, maybe_droplevel

from factorlab.factors.library.skew.base import SkewFactor


class MaxMin(SkewFactor):
    """
    Computes max - abs(min) return over a rolling window.

    Extreme-return measures are widely used as proxies for skewness and lottery-like
    behavior in asset returns. For example, Bali, Cakici & Whitelaw (2011) show that
    MAX (the single largest return in a rolling window) predicts the cross-section
    of stock returns.

    Parameters
    ----------
    n_top : int, optional
        Number of top returns to average for the calculation.

    Notes
    -----
    Instance variables match the parameters. Use the class constructor
    to set them, and access them directly via attributes if needed.
    """

    def __init__(self,
                 n_top: Optional[int] = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.name = 'MaxMin'
        self.description = 'Skewness factor calculated using the max - abs(min) of asset returns.'
        self.n_top = n_top

    def _compute_skew(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the extreme-return skew factor.

        Parameters
        ----------
        df : pd.DataFrame
            Input DataFrame containing the required return column.

        Returns
        -------
        pd.DataFrame
            A DataFrame with the computed extreme-return factor.
        """
        df_sub = df[[self.return_col]].sort_index()
        g = grouped(df_sub)
        min_p = min(int(self.n_top), self.window_size) if (self.n_top is not None and self.n_top > 1) else self.window_size
        w = g.expanding(min_periods=min_p) if self.window_type == 'expanding' else g.rolling(self.window_size, min_periods=min_p)

        if self.n_top is not None and self.n_top > 1:
            n_top = int(self.n_top)

            def _top_mean(x: np.ndarray) -> float:
                fin = x[np.isfinite(x)]
                if len(fin) < n_top:
                    return np.nan
                return float(np.mean(np.sort(fin)[-n_top:]))

            def _bot_mean(x: np.ndarray) -> float:
                fin = x[np.isfinite(x)]
                if len(fin) < n_top:
                    return np.nan
                return float(np.mean(np.sort(fin)[:n_top]))

            max_ret = w.apply(_top_mean, raw=True)
            min_ret = w.apply(_bot_mean, raw=True).abs()
        else:
            max_ret = w.max()
            min_ret = w.min().abs()

        max_min_ret = maybe_droplevel(max_ret - min_ret, level=0).reindex(df.index)
        return max_min_ret[[self.return_col]].rename(columns={self.return_col: 'skew'})

