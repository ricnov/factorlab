import pandas as pd
import numpy as np

from factorlab.factors.library.liquidity.base import LiquidityFactor
from factorlab.core.utils.utils import grouped, maybe_droplevel


class HighLowSpreadEstimator(LiquidityFactor):
    """
    Computes the high-low spread estimator from Corwin & Schultz (2011),
    which estimates bid-ask spreads using high/low price ranges over two days.

    This nonparametric estimator is useful for liquidity analytics when quote data is unavailable.

    See: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1106193

    Parameters
    ----------
    high_col : str, default "high"
        Column name for high prices.
    low_col : str, default "low"
        Column name for low prices.
    close_col : str, default "close"
        Column name for close prices.
    output_col : str, default "hl_spread"
        Name of the output column to store the spread estimate.

    """

    def __init__(
            self,
            high_col: str = "high",
            low_col: str = "low",
            close_col: str = "close",
            output_col: str = "hl_spread",
            **kwargs
    ):
        super().__init__(**kwargs)

        self.name = "HighLowSpreadEstimator"
        self.description = "High-Low Spread Estimator from Corwin & Schultz (2011)"
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col
        self.output_col = output_col

    @property
    def inputs(self):
        return [self.high_col, self.low_col, self.close_col]

    def _compute_liquidity(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the high-low spread estimator per asset on active trading bars.
        """
        is_multi = isinstance(df.index, pd.MultiIndex)
        df_sorted = df[[self.high_col, self.low_col, self.close_col]].sort_index().astype(float)

        valid_bar = (
            (df_sorted[self.high_col] > 0.0)
            & (df_sorted[self.low_col] > 0.0)
            & (df_sorted[self.close_col] > 0.0)
            & (df_sorted[self.high_col] >= df_sorted[self.low_col])
        )
        high = df_sorted[self.high_col].where(valid_bar, np.nan)
        low = df_sorted[self.low_col].where(valid_bar, np.nan)
        close = df_sorted[self.close_col].where(valid_bar, np.nan)

        def _cs_single(h: pd.Series, l: pd.Series, c: pd.Series) -> pd.Series:
            valid_idx = h.notna() & l.notna() & c.notna()
            hc, lc, cc = h[valid_idx], l[valid_idx], c[valid_idx]
            if len(hc) < 2:
                return pd.Series(np.nan, index=h.index, dtype="float64")
            ph, pl, pc = hc.shift(1), lc.shift(1), cc.shift(1)
            gap_up = (lc - pc).clip(lower=0.0)
            gap_down = (pc - hc).clip(lower=0.0)
            h_adj = hc - gap_up + gap_down
            l_adj = lc - gap_up + gap_down

            h_2d = np.maximum(ph, h_adj)
            l_2d = np.minimum(pl, l_adj).where(lambda x: x > 0.0, np.nan)

            B = (np.log(hc / lc)) ** 2 + (np.log(ph / pl)) ** 2
            G = (np.log(h_2d / l_2d)) ** 2

            denom = 3.0 - 2.0 * np.sqrt(2.0)
            alpha = (np.sqrt(2.0 * B) - np.sqrt(B)) / denom - np.sqrt(G / denom)
            alpha = np.clip(alpha, 0.0, None)
            s_est = (2.0 * (np.exp(alpha) - 1.0)) / (1.0 + np.exp(alpha))
            if self.smooth:
                s_est = self._get_ts_window_op(s_est).mean()
            return s_est.reindex(h.index)

        if is_multi:
            parts = []
            for _, grp in pd.DataFrame({"h": high, "l": low, "c": close}).groupby(level=1, sort=False):
                parts.append(_cs_single(grp["h"], grp["l"], grp["c"]))
            S = pd.concat(parts).reindex(df.index).rename(self.output_col) if parts else pd.Series(dtype="float64", index=df.index, name=self.output_col)
        else:
            S = _cs_single(high, low, close).reindex(df.index).rename(self.output_col)

        return S
