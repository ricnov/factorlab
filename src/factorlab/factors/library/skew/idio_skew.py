import numpy as np
import pandas as pd
from typing import List, Union

from factorlab.factors.library.skew.base import SkewFactor


class ISkew(SkewFactor):
    """
    Computes the idiosyncratic skewness of an asset's returns (Boyer, Mitton & Vorkink, 2010)
    from within-window OLS residuals over `[t - W + 1 .. t]`.
    """

    def __init__(self,
                 factor_cols: Union[str, List[str]] = 'market',
                 **kwargs):
        super().__init__(**kwargs)
        self.name = 'ISkew'
        self.description = 'Idiosyncratic skewness factor calculated using within-window OLS residuals.'
        self.factor_cols = list(factor_cols) if isinstance(factor_cols, (list, tuple)) else [factor_cols]

    @property
    def inputs(self) -> List[str]:
        return [self.return_col] + self.factor_cols

    def _iskew_single_asset(self, sub: pd.DataFrame) -> pd.Series:
        n, w, k = len(sub), int(self.window_size), len(self.factor_cols)
        min_req = max(w, k + 3, 3)
        if n < min_req:
            return pd.Series(np.nan, index=sub.index, dtype="float64")

        y_arr = sub[self.return_col].to_numpy(dtype="float64")
        x_arr = sub[self.factor_cols].to_numpy(dtype="float64")
        out = np.full(n, np.nan, dtype="float64")

        for i in range(min_req - 1, n):
            lo = 0 if self.window_type == 'expanding' else max(0, i - w + 1)
            yw, xw = y_arr[lo : i + 1], x_arr[lo : i + 1]
            valid = np.isfinite(yw) & np.all(np.isfinite(xw), axis=1)
            m = int(valid.sum())
            if m < min_req:
                continue
            xw_v = xw[valid]
            if np.any(np.std(xw_v, axis=0, ddof=1) <= 1e-15):
                continue
            yw_v = yw[valid]
            X_des = np.column_stack([np.ones(m, dtype="float64"), xw_v])
            coef, _, _, _ = np.linalg.lstsq(X_des, yw_v, rcond=None)
            resid = yw_v - (X_des @ coef)
            # OLS with intercept enforces mean(resid) == 0; compute adjusted Fisher-Pearson sample skewness
            rc = resid - float(np.mean(resid))
            s2 = float(np.dot(rc, rc)) / float(m - 1)
            if s2 <= 1e-30:
                continue
            m3 = float(np.mean(rc ** 3))
            m2 = float(np.mean(rc ** 2))
            if m2 <= 1e-30:
                continue
            out[i] = float((np.sqrt(m * (m - 1.0)) / float(m - 2.0)) * (m3 / (m2 ** 1.5)))

        return pd.Series(out, index=sub.index, dtype="float64")

    def _compute_skew(self, df: pd.DataFrame) -> pd.DataFrame:
        df_s = df[[self.return_col] + self.factor_cols].sort_index()
        if isinstance(df_s.index, pd.MultiIndex):
            parts = [self._iskew_single_asset(grp) for _, grp in df_s.groupby(level=1, sort=False)]
            iskew_s = pd.concat(parts).reindex(df.index) if parts else pd.Series(dtype="float64", index=df.index)
        else:
            iskew_s = self._iskew_single_asset(df_s).reindex(df.index)
        return iskew_s.to_frame('skew')
