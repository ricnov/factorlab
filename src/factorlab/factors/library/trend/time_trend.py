from __future__ import annotations
import numpy as np
import pandas as pd
from typing import List
from factorlab.factors.library.trend.base import TrendFactor


class TimeTrend(TrendFactor):
    """
    Computes the time trend factor by regressing (log) price on a constant and centered time trend.
    """
    def __init__(self,
                 target_col: Optional[str] = None,
                 log: bool = True,
                 scale: bool = False,
                 **kwargs):
        popped_in = kwargs.pop('input_col', None)
        eff_col = target_col if target_col is not None else (popped_in if popped_in is not None else 'close')
        super().__init__(input_col=eff_col, scale=scale, **kwargs)
        self.name = 'TimeTrend'
        self.description = 'Time Trend factor computed via rolling linear regression of price on time.'
        self.target_col = eff_col
        self.log = log

    @property
    def inputs(self) -> List[str]:
        return [self.target_col]

    def _fit_slope_1d(self, s: pd.Series) -> pd.Series:
        arr = s.to_numpy(dtype="float64")
        if self.log:
            arr = np.where(arr > 0.0, np.log(arr), np.nan)
        n = len(arr)
        w = max(2, int(self.window_size))
        out = np.full(n, np.nan, dtype="float64")
        is_exp = self.window_type == 'expanding'
        for i in range(w - 1, n):
            yw = arr[: i + 1] if is_exp else arr[i - w + 1: i + 1]
            t = np.arange(len(yw), dtype="float64")
            valid = np.isfinite(yw)
            if valid.sum() < 2 or not np.isfinite(yw[-1]):
                continue
            tv = t[valid] - np.mean(t[valid])
            yv = yw[valid] - np.mean(yw[valid])
            denom = float(np.dot(tv, tv))
            if denom > 0.0:
                out[i] = float(np.dot(tv, yv) / denom)
        return pd.Series(out, index=s.index, dtype="float64")

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        s_sorted = df[self.target_col].sort_index()
        if isinstance(s_sorted.index, pd.MultiIndex):
            parts = [self._fit_slope_1d(grp) for _, grp in s_sorted.groupby(level=1, sort=False)]
            res = pd.concat(parts).reindex(df.index) if parts else pd.Series(dtype="float64", index=df.index)
        else:
            res = self._fit_slope_1d(s_sorted).reindex(df.index)
        return res.to_frame('trend')
