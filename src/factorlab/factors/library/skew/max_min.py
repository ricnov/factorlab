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
        if n_top is not None:
            if int(n_top) < 1:
                raise ValueError("n_top must be >= 1.")
            if self.window_type != 'expanding' and int(n_top) > int(self.window_size):
                raise ValueError(f"n_top ({n_top}) cannot exceed window_size ({self.window_size}).")
        self.name = 'MaxMin'
        self.description = 'Skewness factor calculated using location-invariant extreme return asymmetry.'
        self.n_top = int(n_top) if n_top is not None else None

    def _compute_skew(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes location-invariant extreme-return asymmetry:
            (top_ret - median_ret) - (median_ret - bot_ret) = top_ret + bot_ret - 2 * median_ret.
        """
        df_sub = df[[self.return_col]].sort_index()
        g = grouped(df_sub)
        min_p = min(int(self.n_top), self.window_size) if (self.n_top is not None and self.n_top > 1) else self.window_size
        w = g.expanding(min_periods=min_p) if self.window_type == 'expanding' else g.rolling(self.window_size, min_periods=min_p)

        med_ret = w.median()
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
            min_ret = w.apply(_bot_mean, raw=True)
        else:
            max_ret = w.max()
            min_ret = w.min()

        asym = maybe_droplevel((max_ret + min_ret) - 2.0 * med_ret, level=0).reindex(df.index)
        return asym[[self.return_col]].rename(columns={self.return_col: 'skew'})

