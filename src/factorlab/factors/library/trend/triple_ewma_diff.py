from __future__ import annotations
import pandas as pd
import numpy as np
from factorlab.factors.library.trend.base import TrendFactor


class TripleEWMADifference(TrendFactor):
    """
    Computes the exponentially weighted moving average (EWMA) crossover trend factor for 3 different short
    and long window combinations.

    A CTA-momentum signal, based on the cross-over of multiple exponentially weighted moving averages (EWMA) with
    different half-lives.

    Computed as described in Dissecting Investment Strategies in the Cross-Section and Time Series:
    https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2695101

    Span parameter is used instead of halflife in the ewm function.
    """
    def __init__(self,
                 input_col: str = 'close',
                 signal: bool = True,
                 scale: bool = False,
                 smooth: bool = False,
                 **kwargs):
        """
        Constructor.

        Parameters
        ----------
        signal: bool, default True
            Converts normalized ewma crossover values to signal between -1 and 1.

        """
        super().__init__(scale=scale, smooth=smooth, **kwargs)
        self.name = 'TripleEWMADifference'
        self.description = 'Triple EWMA Difference trend factor.'
        self.input_col = input_col
        self.signal = signal

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the Baz et al. (2015) multi-scale EWMA crossover trend indicator.
        """
        is_multi = isinstance(df.index, pd.MultiIndex)

        def span_to_halflife(span):
            alpha = 2.0 / (span + 1.0)
            return float(np.ceil(np.log(0.5) / np.log(1.0 - alpha)))

        base_hl = max(1.0, span_to_halflife(self.window_size))
        hl_s = [base_hl, base_hl * 2.0, base_hl * 4.0]
        hl_l = [h * 3.0 for h in hl_s]

        s_sorted = df[self.input_col].sort_index().astype("float64")
        price_wide = s_sorted.unstack() if is_multi else s_sorted.to_frame(self.input_col)

        price_std = price_wide.rolling(63, min_periods=10).std().replace(0.0, np.nan)
        signals = []
        for hs, hl in zip(hl_s, hl_l):
            x_k = price_wide.ewm(halflife=hs).mean() - price_wide.ewm(halflife=hl).mean()
            y_k = x_k / price_std
            y_std = y_k.rolling(252, min_periods=20).std().replace(0.0, np.nan)
            z_k = y_k / y_std
            if self.signal:
                sig_k = (z_k * np.exp(-(z_k ** 2) / 4.0)) / 0.89
            else:
                sig_k = z_k
            signals.append(sig_k)

        ewma_wide = sum(signals) / float(len(signals))
        ewma_wide = ewma_wide.replace([np.inf, -np.inf], np.nan).ffill()

        if is_multi:
            ewma_diff = ewma_wide.stack(future_stack=True).reindex(df.index)
        else:
            ewma_diff = ewma_wide.iloc[:, 0].reindex(df.index)

        return ewma_diff.to_frame('trend')
