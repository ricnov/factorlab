from __future__ import annotations
import numpy as np
import pandas as pd
from typing import List, Union

from factorlab.factors.library.trend.base import TrendFactor


class AlphaMomentum(TrendFactor):
    """
    Constant term/coefficient (alpha) from fitting a rolling or expanding OLS linear regression
    of asset returns on benchmark/factor returns (Hühn & Scholz, 2018).
    """
    def __init__(self,
                 return_col: str = 'ret',
                 factor_cols: Union[str, List[str]] = 'market',
                 scale: bool = False,
                 **kwargs):
        super().__init__(input_col=return_col, scale=scale, **kwargs)
        self.name = 'AlphaMomentum'
        self.description = ('Alpha Momentum factor computes alpha term via rolling linear regression '
                            'of asset returns on factor returns.')
        self.return_col = return_col
        self.factor_cols = list(factor_cols) if isinstance(factor_cols, (list, tuple)) else [factor_cols]

    @property
    def inputs(self) -> List[str]:
        return [self.return_col] + self.factor_cols

    def _alpha_single(self, sub: pd.DataFrame) -> pd.Series:
        n, w, k = len(sub), int(self.window_size), len(self.factor_cols)
        min_req = max(w, k + 2)
        out = np.full(n, np.nan, dtype="float64")
        if n < min_req:
            return pd.Series(out, index=sub.index, dtype="float64")

        if k == 1 and self.window_type != 'expanding':
            y_raw = sub[self.return_col].astype("float64")
            x_raw = sub[self.factor_cols[0]].astype("float64")
            valid = np.isfinite(y_raw) & np.isfinite(x_raw)
            y, x = y_raw.where(valid), x_raw.where(valid)
            beta = y.rolling(w, min_periods=w).cov(x) / x.rolling(w, min_periods=w).var().replace(0.0, np.nan)
            alpha_s = y.rolling(w, min_periods=w).mean() - beta * x.rolling(w, min_periods=w).mean()
            return alpha_s.astype("float64")

        y_arr = sub[self.return_col].to_numpy(dtype="float64")
        x_arr = sub[self.factor_cols].to_numpy(dtype="float64")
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
            X_des = np.column_stack([np.ones(m, dtype="float64"), xw_v])
            coef, _, _, _ = np.linalg.lstsq(X_des, yw[valid], rcond=None)
            out[i] = float(coef[0])
        return pd.Series(out, index=sub.index, dtype="float64")

    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        df_s = df[[self.return_col] + self.factor_cols].sort_index()
        if isinstance(df_s.index, pd.MultiIndex):
            parts = [self._alpha_single(grp) for _, grp in df_s.groupby(level=1, sort=False)]
            alpha_s = pd.concat(parts).reindex(df.index) if parts else pd.Series(dtype="float64", index=df.index)
        else:
            alpha_s = self._alpha_single(df_s).reindex(df.index)
        return alpha_s.to_frame('trend')
