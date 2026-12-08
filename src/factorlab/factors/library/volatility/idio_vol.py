import numpy as np
import pandas as pd
from typing import List, Union

from factorlab.factors.library.volatility.base import VolFactor


class IVol(VolFactor):
    """
    Computes the idiosyncratic vol of an asset's returns (Ang, Hodrick, Xing & Zhang, 2006)
    as the within-window OLS residual standard deviation sqrt(SSR / (N - K - 1)).
    """

    def __init__(self,
                 factor_cols: Union[str, List[str]] = 'market',
                 **kwargs):
        super().__init__(**kwargs)
        self.name = 'IVol'
        self.description = 'Idiosyncratic vol factor calculated using within-window OLS residuals.'
        self.factor_cols = list(factor_cols) if isinstance(factor_cols, (list, tuple)) else [factor_cols]

    @property
    def inputs(self) -> List[str]:
        return [self.input_col] + self.factor_cols

    def validate_inputs(self, df: pd.DataFrame) -> None:
        if self.input_col == 'ret' and 'ret' not in df.columns and 'close' in df.columns:
            missing = set(['close'] + self.factor_cols) - set(df.columns)
            if missing:
                raise ValueError(f"Missing required columns for feature '{self.name}': {missing}")
            return
        super().validate_inputs(df)

    def _ivol_single_asset(self, sub: pd.DataFrame) -> pd.Series:
        n, w, k = len(sub), int(self.window_size), len(self.factor_cols)
        min_req = max(w, k + 2) if self.window_type != 'expanding' else max(min(w, max(k + 2, 2)), k + 2)
        if self.window_type == 'expanding':
            min_req = max(w, k + 2)
        if n < min_req:
            return pd.Series(np.nan, index=sub.index, dtype="float64")

        y_arr = sub[self.input_col].to_numpy(dtype="float64")
        x_arr = sub[self.factor_cols].to_numpy(dtype="float64")
        out = np.full(n, np.nan, dtype="float64")

        for i in range(min_req - 1, n):
            lo = 0 if self.window_type == 'expanding' else max(0, i - w + 1)
            yw, xw = y_arr[lo : i + 1], x_arr[lo : i + 1]
            valid = np.isfinite(yw) & np.all(np.isfinite(xw), axis=1)
            m = int(valid.sum())
            if m < max(w if self.window_type != 'expanding' else min_req, k + 2):
                continue
            xw_v = xw[valid]
            if np.any(np.std(xw_v, axis=0, ddof=1) <= 1e-15):
                continue
            yw_v = yw[valid]
            X_des = np.column_stack([np.ones(m, dtype="float64"), xw_v])
            coef, _, _, _ = np.linalg.lstsq(X_des, yw_v, rcond=None)
            resid = yw_v - (X_des @ coef)
            dof = max(1, m - k - 1)
            out[i] = float(np.sqrt(max(0.0, float(np.dot(resid, resid))) / float(dof)))

        s_out = pd.Series(out, index=sub.index, dtype="float64")
        if self.window_type == 'ewm':
            s_out = s_out.ewm(span=w, min_periods=1).mean()
        return s_out

    def _compute_vol(self, df: pd.DataFrame) -> pd.DataFrame:
        work_df = df.copy()
        if self.input_col == 'ret' and 'ret' not in work_df.columns and 'close' in work_df.columns:
            s_close = work_df['close'].sort_index()
            if isinstance(s_close.index, pd.MultiIndex):
                work_df['ret'] = s_close.groupby(level=1).pct_change(fill_method=None).reindex(work_df.index)
            else:
                work_df['ret'] = s_close.pct_change(fill_method=None).reindex(work_df.index)

        df_s = work_df[[self.input_col] + self.factor_cols].sort_index()
        if isinstance(df_s.index, pd.MultiIndex):
            parts = [self._ivol_single_asset(grp) for _, grp in df_s.groupby(level=1, sort=False)]
            ivol_s = pd.concat(parts).reindex(work_df.index) if parts else pd.Series(dtype="float64", index=work_df.index)
        else:
            ivol_s = self._ivol_single_asset(df_s).reindex(work_df.index)

        work_df[self.output_col] = ivol_s
        return work_df
