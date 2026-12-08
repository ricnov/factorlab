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


class Betas(RollingOLSFeatureBase):
    """Fixed Betas feature: string name/description + SingleIndex & MultiIndex."""

    def __init__(self, target_col: str, feature_col: str, output_col: str = "beta", model: str = "linear", window_type: str = "rolling", window_size: int = 60):
        if model != "linear":
            raise ValueError(f"Unsupported model '{model}'. Only 'linear' is supported.")
        super().__init__(target_col=target_col, feature_col=feature_col, output_col=output_col, window_size=window_size, window_type=window_type, name="Beta", description="Rolling/expanding OLS beta.")
        self.model = model
        self.window_type = window_type

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform().")
        df = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df)
        df_s = df.sort_index()
        if isinstance(df_s.index, pd.MultiIndex):
            parts = [self._rolling_ols_1d(g)[1] for _, g in df_s[[self.target_col, self.feature_col]].groupby(level=1)]
            betas = pd.concat(parts) if parts else pd.Series(dtype=float)
        else:
            _, betas, _ = self._rolling_ols_1d(df_s)
        df[self.output_col] = betas.reindex(df.index)
        return df

