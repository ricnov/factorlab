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

        def span_to_halflife(span: float) -> float:
            if float(span) <= 1.0:
                return 1.0
            alpha = 2.0 / (float(span) + 1.0)
            return max(1.0, float(np.ceil(np.log(0.5) / np.log(1.0 - alpha))))

        base_span = self.kwargs.get("short_window_size", self.window_size)
        base_hl = max(1.0, span_to_halflife(base_span))
        hl_s = [base_hl, base_hl * 2.0, base_hl * 4.0]
        if "long_window_size" in self.kwargs and "short_window_size" in self.kwargs:
            ratio = max(1.5, float(self.kwargs["long_window_size"]) / max(1.0, float(self.kwargs["short_window_size"])))
        else:
            ratio = 3.0
        hl_l = [h * ratio for h in hl_s]

        def _single_series(s: pd.Series) -> pd.Series:
            valid_mask = s.notna()
            s_clean = s.dropna()
            if len(s_clean) < 20:
                return pd.Series(np.nan, index=s.index, dtype="float64")
            p_std = s_clean.rolling(63, min_periods=10).std().replace(0.0, np.nan)
            sigs = []
            for hs, hl in zip(hl_s, hl_l):
                x_k = s_clean.ewm(halflife=hs).mean() - s_clean.ewm(halflife=hl).mean()
                y_k = x_k / p_std
                y_std = y_k.rolling(252, min_periods=20).std().replace(0.0, np.nan)
                z_k = y_k / y_std
                sig_k = (z_k * np.exp(-(z_k ** 2) / 4.0)) / 0.89 if self.signal else z_k
                sigs.append(sig_k)
            out_clean = (sum(sigs) / float(len(sigs))).replace([np.inf, -np.inf], np.nan)
            return out_clean.reindex(s.index).where(valid_mask, np.nan)

        s_sorted = df[self.input_col].sort_index().astype("float64")
        if is_multi:
            parts = [_single_series(grp) for _, grp in s_sorted.groupby(level=1, sort=False)]
            ewma_diff = pd.concat(parts).reindex(df.index) if parts else pd.Series(dtype="float64", index=df.index)
        else:
            ewma_diff = _single_series(s_sorted).reindex(df.index)

        return ewma_diff.to_frame('trend')
