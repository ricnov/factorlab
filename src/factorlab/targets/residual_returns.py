"""Auto-installed by apply_factorlab_upgrades.py from targets_completed.py."""

from typing import List, Optional, Union
import numpy as np
import pandas as pd

from factorlab.core.utils.utils import to_dataframe
from factorlab.targets.base import Target


class ResidualReturns(Target):
    """Cross-sectionally orthogonalized residual returns target via OLS."""

    def __init__(self, return_col: str = "fwd_ret_1", factor_cols: Union[str, List[str]] = "market", axis: str = "cs", add_intercept: bool = True, min_obs: int = 5, output_col: Optional[str] = None):
        if axis not in {"cs"}: raise ValueError("Currently supports cross-sectional neutralization ('cs').")
        super().__init__(name="ResidualReturns", description="Cross-sectionally orthogonalized residual returns.")
        self.return_col = return_col
        self.factor_cols = [factor_cols] if isinstance(factor_cols, str) else list(factor_cols)
        self.axis, self.add_intercept, self.min_obs = axis, add_intercept, min_obs
        self.output_col = output_col or f"{return_col}_resid"

    @property
    def inputs(self) -> List[str]: return [self.return_col] + self.factor_cols

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "ResidualReturns":
        self.validate_inputs(to_dataframe(X)); self._is_fitted = True; return self

    def _ols_residuals(self, group: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=group.index, dtype=float)
        valid = group[[self.return_col] + self.factor_cols].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if len(valid) < max(self.min_obs, len(self.factor_cols) + int(self.add_intercept) + 1):
            return out
        y_vec = valid[self.return_col].to_numpy(dtype=float)
        X_mat = valid[self.factor_cols].to_numpy(dtype=float)
        if self.add_intercept: X_mat = np.column_stack([np.ones(len(valid)), X_mat])
        beta, _, _, _ = np.linalg.lstsq(X_mat, y_vec, rcond=None)
        out.loc[valid.index] = y_vec - X_mat @ beta
        return out

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted: raise RuntimeError(f"Transform '{self.name}' must be fitted before transform().")
        df = to_dataframe(X).copy(deep=True); self.validate_inputs(df)
        if not isinstance(df.index, pd.MultiIndex): raise ValueError("ResidualReturns(axis='cs') requires MultiIndex.")
        cols = [self.return_col] + self.factor_cols
        parts = [self._ols_residuals(grp) for _, grp in df[cols].groupby(level=0)]
        resids = pd.concat(parts) if parts else pd.Series(dtype=float)
        df[self.output_col] = resids.reindex(df.index)
        return df

