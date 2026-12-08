from __future__ import annotations
import numpy as np
import pandas as pd

from factorlab.factors.library.reversal.base import ReversalFactor


class LinearDeviation(ReversalFactor):
    """
    Computes the linear deviation reversal factor as the endpoint OLS residual from a local linear time trend.
    """
    def __init__(self, window_type='rolling', **kwargs):
        super().__init__(window_type=window_type, **kwargs)
        self.name = 'LinearDeviation'
        self.description = 'Linear Deviation reversal factor.'

    def _detrend_single(self, s: pd.Series) -> pd.Series:
        arr = s.to_numpy(dtype="float64")
        n = len(arr)
        w = max(3, int(self.window_size))
        min_req = max(3, int(self.min_periods)) if self.window_type == 'expanding' else w
        out = np.full(n, np.nan, dtype="float64")
        if n < min_req:
            return pd.Series(out, index=s.index, dtype="float64")

        t_grid = np.arange(n, dtype="float64")
        for i in range(min_req - 1, n):
            if not np.isfinite(arr[i]):
                continue
            lo = 0 if self.window_type == 'expanding' else max(0, i - w + 1)
            yw = arr[lo : i + 1]
            tw = t_grid[lo : i + 1]
            valid = np.isfinite(yw)
            m = int(valid.sum())
            if m < min_req:
                continue
            X_des = np.column_stack([np.ones(m, dtype="float64"), tw[valid]])
            coef, _, _, _ = np.linalg.lstsq(X_des, yw[valid], rcond=None)
            out[i] = float(arr[i] - (coef[0] + coef[1] * t_grid[i]))

        return pd.Series(out, index=s.index, dtype="float64")

    def _compute_reversal(self, df: pd.DataFrame) -> pd.DataFrame:
        s_sorted = df[self.input_col].sort_index().astype("float64")
        if isinstance(s_sorted.index, pd.MultiIndex):
            parts = [self._detrend_single(grp) for _, grp in s_sorted.groupby(level=1, sort=False)]
            resid = pd.concat(parts).reindex(df.index) if parts else pd.Series(dtype="float64", index=df.index)
        else:
            resid = self._detrend_single(s_sorted).reindex(df.index)
        return resid.to_frame('reversal')
