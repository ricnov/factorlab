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
        Computes the high-low spread estimator.

        Parameters
        ----------
        df: pd.DataFrame
            The input DataFrame containing the required high, low, and close price columns.

        Returns
        -------
        pd.Series
            A Series with the computed high-low spread estimates in the specified output column.

        """

        is_multi = isinstance(df.index, pd.MultiIndex)
        df_sorted = df[[self.high_col, self.low_col, self.close_col]].sort_index().astype(float)
        df_unstacked = df_sorted.unstack() if is_multi else df_sorted

        high = df_unstacked[self.high_col].where(lambda x: x > 0.0, np.nan)
        low = df_unstacked[self.low_col].where(lambda x: x > 0.0, np.nan)
        close = df_unstacked[self.close_col].where(lambda x: x > 0.0, np.nan)

        prev_high = high.shift(1)
        prev_low = low.shift(1)
        prev_close = close.shift(1)

        # Corwin & Schultz (2012, Sec. I.E): adjust day t high/low for overnight gap vs C_{t-1}
        # ONLY when forming the 2-day range G; keep single-day log(H_t / L_t) unadjusted in B.
        gap_up = (low - prev_close).clip(lower=0.0)
        gap_down = (prev_close - high).clip(lower=0.0)
        high_adj = high - gap_up + gap_down
        low_adj = low - gap_up + gap_down

        high_2d = np.maximum(prev_high, high_adj)
        low_2d = np.minimum(prev_low, low_adj).where(lambda x: x > 0.0, np.nan)

        B = (np.log(high / low)) ** 2 + (np.log(prev_high / prev_low)) ** 2
        G = (np.log(high_2d / low_2d)) ** 2

        denom = 3.0 - 2.0 * np.sqrt(2.0)
        alpha = (np.sqrt(2.0 * B) - np.sqrt(B)) / denom - np.sqrt(G / denom)
        alpha = np.clip(alpha, 0.0, None)

        S = (2.0 * (np.exp(alpha) - 1.0)) / (1.0 + np.exp(alpha))

        if self.smooth:
            S = self._get_ts_window_op(S).mean()

        if is_multi:
            S = S.stack(future_stack=True).reindex(df.index).rename(self.output_col)
        else:
            S = S.reindex(df.index).rename(self.output_col)

        return S
