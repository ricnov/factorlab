"""Auto-installed by apply_factorlab_upgrades.py from targets_completed.py."""

from typing import List, Optional, Union
import numpy as np
import pandas as pd

from factorlab.core.utils.utils import to_dataframe
from factorlab.targets.base import Target


class ResidualReturns(Target):
    """Cross-sectionally ('cs') or time-series ('ts') orthogonalized residual returns target via OLS."""

    def __init__(
        self,
        return_col: str = "fwd_ret_1",
        factor_cols: Union[str, List[str]] = "market",
        axis: str = "cs",
        add_intercept: bool = True,
        min_obs: int = 5,
        window_type: str = "rolling",
        window_size: int = 60,
        output_col: Optional[str] = None,
    ):
        if axis not in {"cs", "ts"}:
            raise ValueError("axis must be 'cs' or 'ts'.")
        if window_type not in {"rolling", "expanding"}:
            raise ValueError("window_type must be 'rolling' or 'expanding'.")
        super().__init__(name="ResidualReturns", description="Factor-orthogonalized residual returns.")
        self.return_col = return_col
        self.factor_cols = [factor_cols] if isinstance(factor_cols, str) else list(factor_cols)
        self.axis, self.add_intercept, self.min_obs = axis, bool(add_intercept), int(min_obs)
        self.window_type, self.window_size = window_type, int(window_size)
        self.output_col = output_col or f"{return_col}_resid"

    @property
    def inputs(self) -> List[str]: return [self.return_col] + self.factor_cols

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "ResidualReturns":
        self.validate_inputs(to_dataframe(X)); self._is_fitted = True; return self

    def _ols_residuals_cs(self, group: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=group.index, dtype=float)
        valid = group[[self.return_col] + self.factor_cols].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < max(self.min_obs, len(self.factor_cols) + int(self.add_intercept) + 1):
            return out
        y_vec = valid[self.return_col].to_numpy(dtype=float)
        X_raw = valid[self.factor_cols].to_numpy(dtype=float)
        # Drop cross-sectionally constant factor columns (e.g. market return on date t) when add_intercept=True
        if self.add_intercept:
            varying = np.std(X_raw, axis=0, ddof=0) > 1e-15
            X_mat = np.column_stack([np.ones(len(valid)), X_raw[:, varying]]) if np.any(varying) else np.ones((len(valid), 1))
        else:
            X_mat = X_raw
        beta, _, _, _ = np.linalg.lstsq(X_mat, y_vec, rcond=None)
        out.loc[valid.index] = y_vec - X_mat @ beta
        return out

    def _ols_residuals_ts(self, sub: pd.DataFrame) -> pd.Series:
        n, w, k = len(sub), self.window_size, len(self.factor_cols)
        min_req = max(self.min_obs, k + int(self.add_intercept) + 1, w if self.window_type == "rolling" else self.min_obs)
        out = np.full(n, np.nan, dtype=float)
        if n < min_req:
            return pd.Series(out, index=sub.index, dtype=float)
        y_arr = sub[self.return_col].to_numpy(dtype=float)
        x_arr = sub[self.factor_cols].to_numpy(dtype=float)
        for i in range(min_req - 1, n):
            if not (np.isfinite(y_arr[i]) and np.all(np.isfinite(x_arr[i]))):
                continue
            lo = 0 if self.window_type == "expanding" else max(0, i - w + 1)
            yw, xw = y_arr[lo : i + 1], x_arr[lo : i + 1]
            valid = np.isfinite(yw) & np.all(np.isfinite(xw), axis=1)
            m = int(valid.sum())
            if m < min_req:
                continue
            X_v = xw[valid]
            if np.any(np.std(X_v, axis=0, ddof=1) <= 1e-15):
                continue
            X_des = np.column_stack([np.ones(m), X_v]) if self.add_intercept else X_v
            beta, _, _, _ = np.linalg.lstsq(X_des, yw[valid], rcond=None)
            x_now = np.concatenate([[1.0], x_arr[i]]) if self.add_intercept else x_arr[i]
            out[i] = float(y_arr[i] - np.dot(x_now, beta))
        return pd.Series(out, index=sub.index, dtype=float)

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted: raise RuntimeError(f"Transform '{self.name}' must be fitted before transform().")
        df = to_dataframe(X).copy(deep=True); self.validate_inputs(df)
        cols = [self.return_col] + self.factor_cols
        if self.axis == "cs":
            if not isinstance(df.index, pd.MultiIndex):
                raise ValueError("ResidualReturns(axis='cs') requires MultiIndex.")
            parts = [self._ols_residuals_cs(grp) for _, grp in df[cols].groupby(level=0)]
            resids = pd.concat(parts) if parts else pd.Series(dtype=float)
        else:
            df_s = df[cols].sort_index()
            if isinstance(df_s.index, pd.MultiIndex):
                parts = [self._ols_residuals_ts(grp) for _, grp in df_s.groupby(level=1, sort=False)]
                resids = pd.concat(parts) if parts else pd.Series(dtype=float)
            else:
                resids = self._ols_residuals_ts(df_s)
        df[self.output_col] = resids.reindex(df.index)
        return df

