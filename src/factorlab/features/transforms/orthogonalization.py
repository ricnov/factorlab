"""Auto-installed by apply_factorlab_upgrades.py from transforms_fixes.py."""

from typing import List, Optional, Union

import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform
from factorlab.core.utils.utils import to_dataframe


class Orthogonalize(BaseTransform):
    """Klein & Chow (2013) / Lowdin (1970) Symmetric Factor Orthogonalization (`ts` or `cs`)."""

    def __init__(
        self,
        input_cols: Optional[List[str]] = None,
        axis: str = "ts",
        window_type: str = "fixed",
        window_size: int = 60,
        preserve_variance: bool = True,
        suffix: str = "_orth",
    ):
        if axis not in {"ts", "cs"}:
            raise ValueError("axis must be 'ts' or 'cs'.")
        if window_type not in {"fixed", "rolling", "expanding"}:
            raise ValueError("window_type must be 'fixed', 'rolling', or 'expanding'.")
        super().__init__(
            name="Orthogonalize",
            description="Klein & Chow (2013) symmetric Lowdin factor orthogonalization.",
        )
        self.input_cols = input_cols
        self.axis = axis
        self.window_type = window_type
        self.window_size = int(window_size)
        self.preserve_variance = bool(preserve_variance)
        self.suffix = suffix

        self._cols: List[str] = []
        self._mu: Optional[np.ndarray] = None
        self._transform_matrix: Optional[np.ndarray] = None

    @property
    def inputs(self) -> List[str]:
        return self.input_cols or []

    @staticmethod
    def _fit_matrix(arr: np.ndarray, preserve_variance: bool = True) -> tuple:
        mu = np.nanmean(arr, axis=0, keepdims=True)
        xc = arr - mu
        cov = np.atleast_2d(np.cov(xc, rowvar=False))
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        tol = 1e-12 * max(float(np.max(eigvals)), 1e-30)
        safe_eigs = np.where(eigvals > tol, eigvals, 1.0)
        inv_sqrt = np.where(eigvals > tol, safe_eigs ** (-0.5), 0.0)
        s_mat = eigvecs @ np.diag(inv_sqrt) @ eigvecs.T
        if preserve_variance:
            std = np.sqrt(np.maximum(np.diag(cov), 0.0))
            s_mat = s_mat @ np.diag(std)
        return mu, s_mat

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "Orthogonalize":
        df = to_dataframe(X)
        self.validate_inputs(df)
        self._cols = list(self.input_cols) if self.input_cols else df.select_dtypes(include=[np.number]).columns.tolist()
        if len(self._cols) < 2:
            raise ValueError("Orthogonalize requires at least 2 numeric columns.")

        if self.axis == "cs":
            if not isinstance(df.index, pd.MultiIndex):
                raise ValueError("Orthogonalize(axis='cs') requires a MultiIndex (date, ticker).")
            self._is_fitted = True
            return self

        clean = df[self._cols].dropna()
        if len(clean) < 2:
            raise ValueError("Insufficient non-NaN rows for orthogonalization.")
        self._mu, self._transform_matrix = self._fit_matrix(clean.to_numpy(dtype=float), self.preserve_variance)
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform().")

        df = to_dataframe(X).copy(deep=True)
        out_cols = [f"{c}{self.suffix}" for c in self._cols]

        if self.axis == "cs":
            def _cs_orth(grp: pd.DataFrame) -> pd.DataFrame:
                arr = grp[self._cols].to_numpy(dtype=float)
                res = np.full_like(arr, np.nan, dtype=float)
                valid = np.all(np.isfinite(arr), axis=1)
                if int(valid.sum()) > len(self._cols):
                    mu_d, s_d = self._fit_matrix(arr[valid], self.preserve_variance)
                    res[valid] = (arr[valid] - mu_d) @ s_d + mu_d
                return pd.DataFrame(res, index=grp.index, columns=out_cols)

            parts = [_cs_orth(grp) for _, grp in df[self._cols].groupby(level=0)]
            orth_df = pd.concat(parts) if parts else pd.DataFrame(index=df.index, columns=out_cols)
            for oc in out_cols:
                df[oc] = orth_df[oc].reindex(df.index)
            return df

        df_s = df.sort_index()
        def _ts_orth_block(sub_df: pd.DataFrame) -> pd.DataFrame:
            arr = sub_df[self._cols].to_numpy(dtype=float)
            if self.window_type == "fixed":
                orth = (arr - self._mu) @ self._transform_matrix + self._mu
            else:
                n = len(sub_df)
                orth = np.full_like(arr, np.nan, dtype=float)
                for t in range(self.window_size - 1, n):
                    start = (t - self.window_size + 1) if self.window_type == "rolling" else 0
                    sub = arr[start : t + 1]
                    valid = sub[np.all(np.isfinite(sub), axis=1)]
                    if len(valid) >= max(2, len(self._cols)):
                        mu_t, s_t = self._fit_matrix(valid, self.preserve_variance)
                        if np.all(np.isfinite(arr[t])):
                            orth[t] = (arr[t : t + 1] - mu_t) @ s_t + mu_t
            return pd.DataFrame(orth, index=sub_df.index, columns=out_cols)

        if isinstance(df_s.index, pd.MultiIndex):
            parts = [_ts_orth_block(grp) for _, grp in df_s[self._cols].groupby(level=1)]
            orth_df = pd.concat(parts) if parts else pd.DataFrame(index=df_s.index, columns=out_cols)
        else:
            orth_df = _ts_orth_block(df_s)
        for oc in out_cols:
            df[oc] = orth_df[oc].reindex(df.index)
        return df

