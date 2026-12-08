"""Auto-installed by apply_factorlab_upgrades.py from core_features_signals_fixed.py."""

from typing import List, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform
from factorlab.core.utils.utils import to_dataframe


class RollingOLSFeatureBase(BaseTransform):
    """Index-agnostic vectorized rolling & expanding OLS base for Betas and Residuals."""

    def __init__(self, target_col: str, feature_col: str, output_col: str, window_size: int = 60, window_type: str = "rolling", name: str = "RollingOLS", description: str = ""):
        if window_type not in {"rolling", "expanding"}:
            raise ValueError("window_type must be 'rolling' or 'expanding'.")
        if int(window_size) < 2:
            raise ValueError("window_size must be >= 2.")
        super().__init__(name=name, description=description)
        self.target_col = target_col
        self.feature_col = feature_col
        self.output_col = output_col
        self.window_size = int(window_size)
        self.window_type = window_type

    @property
    def inputs(self) -> List[str]:
        return [self.target_col, self.feature_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None):
        self.validate_inputs(to_dataframe(X))
        self._is_fitted = True
        return self

    def _rolling_ols_1d(self, sub: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
        y_raw = sub[self.target_col].astype(float)
        x_raw = sub[self.feature_col].astype(float)
        valid = np.isfinite(y_raw) & np.isfinite(x_raw)
        y = y_raw.where(valid)
        x = x_raw.where(valid)
        w = self.window_size
        if self.window_type == "expanding":
            cov_xy = y.expanding(min_periods=w).cov(x)
            var_x = x.expanding(min_periods=w).var()
            mean_y = y.expanding(min_periods=w).mean()
            mean_x = x.expanding(min_periods=w).mean()
        else:
            cov_xy = y.rolling(w, min_periods=w).cov(x)
            var_x = x.rolling(w, min_periods=w).var()
            mean_y = y.rolling(w, min_periods=w).mean()
            mean_x = x.rolling(w, min_periods=w).mean()
        beta = cov_xy / var_x.replace(0.0, np.nan)
        alpha = mean_y - beta * mean_x
        resid = y_raw - (alpha + beta * x_raw)
        return alpha, beta, resid


class Residuals(RollingOLSFeatureBase):
    """Fixed Residuals feature: string name/description + SingleIndex & MultiIndex."""

    def __init__(self, target_col: str, feature_col: str, output_col: str = "residual", model: str = "linear", window_type: str = "rolling", window_size: int = 60, incl_alpha: bool = False):
        if model != "linear":
            raise ValueError(f"Unsupported model '{model}'. Only 'linear' is supported.")
        super().__init__(target_col=target_col, feature_col=feature_col, output_col=output_col, window_size=window_size, window_type=window_type, name="Residual", description="Rolling/expanding OLS residuals.")
        self.model = model
        self.window_type = window_type
        self.incl_alpha = bool(incl_alpha)

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform().")
        df = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df)
        df_s = df.sort_index()

        def _extract(g: pd.DataFrame) -> pd.Series:
            alpha, _, resid = self._rolling_ols_1d(g)
            return (alpha + resid) if self.incl_alpha else resid

        if isinstance(df_s.index, pd.MultiIndex):
            parts = [_extract(g) for _, g in df_s[[self.target_col, self.feature_col]].groupby(level=1)]
            res = pd.concat(parts) if parts else pd.Series(dtype=float)
        else:
            res = _extract(df_s)
        df[self.output_col] = res.reindex(df.index)
        return df


class IdiosyncraticReturns(BaseTransform):
    """Modernized multi-factor IdiosyncraticReturns feature (required by ISkew & IVol)."""

    def __init__(self, return_col: str = "ret", factor_cols: Union[str, List[str]] = "market", output_col: str = "idio_ret", model: str = "linear", incl_alpha: bool = True, window_type: str = "rolling", window_size: int = 60, **kwargs):
        if window_type not in {"rolling", "expanding"}:
            raise ValueError("window_type must be 'rolling' or 'expanding'.")
        if model != "linear":
            raise ValueError(f"Unsupported model '{model}'. Only 'linear' is supported.")
        if int(window_size) < 2:
            raise ValueError("window_size must be >= 2.")
        super().__init__(name="IdiosyncraticReturns", description="Multi-factor rolling/expanding idiosyncratic returns.")
        self.return_col = return_col
        self.factor_cols = [factor_cols] if isinstance(factor_cols, str) else list(factor_cols)
        self.output_col = output_col
        self.model = model
        self.incl_alpha = bool(incl_alpha)
        self.window_type = window_type
        self.window_size = int(window_size)
        self.kwargs = kwargs

    @property
    def inputs(self) -> List[str]:
        return [self.return_col] + self.factor_cols

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "IdiosyncraticReturns":
        self.validate_inputs(to_dataframe(X))
        self._is_fitted = True
        return self

    def _compute_single_asset(self, sub: pd.DataFrame) -> pd.Series:
        n, w, k = len(sub), self.window_size, len(self.factor_cols)
        min_req = max(w, k + 2)
        if n < min_req:
            return pd.Series(np.nan, index=sub.index, dtype=float)
        if k == 1 and self.window_type == "rolling":
            y_raw, x_raw = sub[self.return_col].astype(float), sub[self.factor_cols[0]].astype(float)
            valid = np.isfinite(y_raw) & np.isfinite(x_raw)
            y, x = y_raw.where(valid), x_raw.where(valid)
            beta = y.rolling(w, min_periods=w).cov(x) / x.rolling(w, min_periods=w).var().replace(0.0, np.nan)
            if self.incl_alpha:
                return y_raw - beta * x_raw
            alpha = y.rolling(w, min_periods=w).mean() - beta * x.rolling(w, min_periods=w).mean()
            return y_raw - (alpha + beta * x_raw)

        y_arr = sub[self.return_col].to_numpy(dtype=float)
        x_arr = sub[self.factor_cols].to_numpy(dtype=float)
        out = np.full(n, np.nan, dtype=float)
        start_i = min_req - 1
        for i in range(start_i, n):
            lo = (i - w + 1) if self.window_type == "rolling" else 0
            yw, xw = y_arr[lo : i + 1], x_arr[lo : i + 1]
            valid = np.isfinite(yw) & np.all(np.isfinite(xw), axis=1)
            if int(valid.sum()) < min_req or not (np.isfinite(y_arr[i]) and np.all(np.isfinite(x_arr[i]))):
                continue
            xw_valid = xw[valid]
            if np.any(np.std(xw_valid, axis=0, ddof=1) <= 1e-15):
                continue
            X_des = np.column_stack([np.ones(int(valid.sum())), xw_valid])
            coef, _, _, _ = np.linalg.lstsq(X_des, yw[valid], rcond=None)
            beta_ret = float(np.dot(x_arr[i], coef[1:]))
            out[i] = (y_arr[i] - beta_ret) if self.incl_alpha else (y_arr[i] - float(coef[0]) - beta_ret)
        return pd.Series(out, index=sub.index, dtype=float)

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform().")
        df = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df)
        df_s = df.sort_index()
        cols = [self.return_col] + self.factor_cols
        if isinstance(df_s.index, pd.MultiIndex):
            parts = [self._compute_single_asset(g) for _, g in df_s[cols].groupby(level=1)]
            idio = pd.concat(parts) if parts else pd.Series(dtype=float)
        else:
            idio = self._compute_single_asset(df_s)
        df[self.output_col] = idio.reindex(df.index)
        return df

