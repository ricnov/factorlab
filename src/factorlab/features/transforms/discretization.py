"""Quantization and discretization transforms."""

from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform
from factorlab.core.utils.utils import to_dataframe


def _empirical_pct(values: np.ndarray, sorted_ref: np.ndarray) -> np.ndarray:
    """Causal percentile rank against fitted reference array (matches pandas average pct rank in-sample)."""
    out = np.full(values.shape[0], np.nan, dtype="float64")
    n = len(sorted_ref)
    if n == 0:
        return out
    valid = np.isfinite(values)
    if not np.any(valid):
        return out
    v = values[valid]
    left = np.searchsorted(sorted_ref, v, side="left")
    right = np.searchsorted(sorted_ref, v, side="right")
    pct = np.where(right > left, (left + 1.0 + right) / (2.0 * n), np.clip((left + 0.5) / n, 1.0 / n, 1.0))
    out[valid] = pct
    return out


class Quantize(BaseTransform):
    """Quantize transform with explicit `inputs`, causal `fixed` state, and isolated `output_col` scaling."""

    def __init__(
        self,
        input_col: str = "zscore",
        output_col: str = "quantile",
        axis: str = "ts",
        bins: Optional[int] = 5,
        window_type: str = "expanding",
        window_size: int = 30,
        min_periods: int = 2,
    ):
        bins_val = 5 if bins is None else int(bins)
        if bins_val <= 1:
            raise ValueError("bins must be greater than 1.")
        if axis not in {"ts", "cs"}:
            raise ValueError("axis must be 'ts' or 'cs'.")
        if window_type not in {"fixed", "rolling", "expanding"}:
            raise ValueError("window_type must be 'fixed', 'rolling', or 'expanding'.")
        if int(window_size) < 1 or int(min_periods) < 1:
            raise ValueError("window_size and min_periods must be >= 1.")
        super().__init__(name="Quantize", description="Quantizes features into discrete bins {1..bins}.")
        self.input_col, self.output_col, self.axis = input_col, output_col, axis
        self.bins = bins_val
        self.window_type, self.window_size, self.min_periods = window_type, int(window_size), int(min_periods)

    @property
    def inputs(self) -> List[str]:
        return [self.input_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "Quantize":
        df = to_dataframe(X)
        self.validate_inputs(df)
        if self.axis == "ts" and self.window_type == "fixed":
            s = df[self.input_col].astype(float)
            if isinstance(df.index, pd.MultiIndex):
                self._fitted_params["sorted_ref"] = {
                    k: np.sort(g.dropna().to_numpy(dtype="float64"))
                    for k, g in s.groupby(level=1)
                }
            else:
                self._fitted_params["sorted_ref"] = np.sort(s.dropna().to_numpy(dtype="float64"))
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before transform().")
        df = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df)
        df_s = df.sort_index()
        s = df_s[self.input_col].astype(float)
        if self.axis == "cs":
            if not isinstance(df_s.index, pd.MultiIndex):
                raise ValueError("axis='cs' requires MultiIndex.")
            pct = s.groupby(level=0).rank(pct=True, method="average")
        elif self.window_type == "fixed" and "sorted_ref" in self._fitted_params:
            ref = self._fitted_params["sorted_ref"]
            if isinstance(df_s.index, pd.MultiIndex) and isinstance(ref, dict):
                parts = []
                for k, grp in s.groupby(level=1, sort=False):
                    arr = grp.to_numpy(dtype="float64")
                    ref_k = ref.get(k, np.empty(0, dtype="float64"))
                    parts.append(pd.Series(_empirical_pct(arr, ref_k), index=grp.index))
                pct = pd.concat(parts).reindex(df_s.index) if parts else pd.Series(dtype=float, index=df_s.index)
            elif not isinstance(df_s.index, pd.MultiIndex) and isinstance(ref, np.ndarray):
                pct = pd.Series(_empirical_pct(s.to_numpy(dtype="float64"), ref), index=df_s.index)
            else:
                raise ValueError("Index structure (MultiIndex vs SingleIndex) does not match fitted Quantize parameters.")
        else:
            def _ts_rank(x: pd.Series) -> pd.Series:
                if self.window_type == "rolling":
                    return x.rolling(self.window_size, min_periods=self.min_periods).rank(pct=True)
                if self.window_type == "expanding":
                    return x.expanding(min_periods=self.min_periods).rank(pct=True)
                return x.rank(pct=True, method="average")

            pct = (
                s.groupby(level=1, group_keys=False).apply(_ts_rank)
                if isinstance(df_s.index, pd.MultiIndex)
                else _ts_rank(s)
            )
        q_vals = np.ceil(pct * self.bins).clip(lower=1.0, upper=float(self.bins)).where(pct.notna(), np.nan)
        df[self.output_col] = q_vals.reindex(df.index).astype("float64")
        return df


class Discretize(BaseTransform):
    """Discretizes continuous features into `bins` discrete bins via 'quantile' or 'uniform' binning."""

    def __init__(
        self,
        input_col: str = "close",
        output_col: str = "discretized",
        bins: int = 5,
        method: str = "quantile",
        axis: str = "ts",
        window_type: str = "expanding",
        window_size: int = 30,
        min_periods: int = 2,
    ):
        if int(bins) <= 1:
            raise ValueError("bins must be greater than 1.")
        if method not in {"quantile", "uniform"}:
            raise ValueError("method must be 'quantile' or 'uniform'.")
        if axis not in {"ts", "cs"}:
            raise ValueError("axis must be 'ts' or 'cs'.")
        if window_type not in {"fixed", "rolling", "expanding"}:
            raise ValueError("window_type must be 'fixed', 'rolling', or 'expanding'.")
        if int(window_size) < 1 or int(min_periods) < 1:
            raise ValueError("window_size and min_periods must be >= 1.")
        super().__init__(name="Discretize", description="Discretizes features into quantile or uniform bins.")
        self.input_col = input_col
        self.output_col = output_col
        self.bins = int(bins)
        self.method = method
        self.axis = axis
        self.window_type = window_type
        self.window_size = int(window_size)
        self.min_periods = int(min_periods)
        self._quantizer: Optional[Quantize] = (
            Quantize(
                input_col=input_col,
                output_col=output_col,
                axis=axis,
                bins=self.bins,
                window_type=window_type,
                window_size=self.window_size,
                min_periods=self.min_periods,
            )
            if method == "quantile"
            else None
        )

    @property
    def inputs(self) -> List[str]:
        return [self.input_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> "Discretize":
        df = to_dataframe(X)
        self.validate_inputs(df)
        if self.method == "quantile":
            self._quantizer = Quantize(
                input_col=self.input_col,
                output_col=self.output_col,
                axis=self.axis,
                bins=self.bins,
                window_type=self.window_type,
                window_size=self.window_size,
                min_periods=self.min_periods,
            )
            self._quantizer.fit(df, y)
        elif self.method == "uniform" and self.axis == "ts" and self.window_type == "fixed":
            s = df[self.input_col].astype(float)
            if isinstance(df.index, pd.MultiIndex):
                bounds: dict[str, Tuple[float, float]] = {}
                for k, grp in s.groupby(level=1):
                    bounds[k] = (float(grp.min()), float(grp.max()))
                self._fitted_params["bounds"] = bounds
            else:
                self._fitted_params["bounds"] = (float(s.min()), float(s.max()))
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before transform().")
        if self.method == "quantile" and self._quantizer is not None:
            return self._quantizer.transform(X)

        df = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df)
        df_s = df.sort_index()
        s = df_s[self.input_col].astype(float)

        if self.axis == "cs":
            if not isinstance(df_s.index, pd.MultiIndex):
                raise ValueError("axis='cs' requires MultiIndex.")
            vmin = s.groupby(level=0).transform("min")
            vmax = s.groupby(level=0).transform("max")
        elif self.window_type == "fixed":
            bounds = self._fitted_params.get("bounds")
            if isinstance(df_s.index, pd.MultiIndex):
                if isinstance(bounds, dict):
                    vmin = pd.Series(
                        [bounds.get(k, (np.nan, np.nan))[0] for k in df_s.index.get_level_values(1)],
                        index=df_s.index,
                        dtype="float64",
                    )
                    vmax = pd.Series(
                        [bounds.get(k, (np.nan, np.nan))[1] for k in df_s.index.get_level_values(1)],
                        index=df_s.index,
                        dtype="float64",
                    )
                else:
                    raise ValueError("Index structure (MultiIndex vs SingleIndex) does not match fitted Discretize parameters.")
            else:
                if isinstance(bounds, tuple):
                    vmin = pd.Series(bounds[0], index=df_s.index, dtype="float64")
                    vmax = pd.Series(bounds[1], index=df_s.index, dtype="float64")
                else:
                    raise ValueError("Index structure (MultiIndex vs SingleIndex) does not match fitted Discretize parameters.")
        else:
            def _ts_bounds(x: pd.Series) -> Tuple[pd.Series, pd.Series]:
                if self.window_type == "rolling":
                    w = x.rolling(self.window_size, min_periods=self.min_periods)
                else:
                    w = x.expanding(min_periods=self.min_periods)
                return w.min(), w.max()

            if isinstance(df_s.index, pd.MultiIndex):
                mins, maxs = [], []
                for _, grp in s.groupby(level=1, sort=False):
                    mn, mx = _ts_bounds(grp)
                    mins.append(mn)
                    maxs.append(mx)
                vmin = pd.concat(mins).reindex(df_s.index) if mins else pd.Series(dtype=float, index=df_s.index)
                vmax = pd.concat(maxs).reindex(df_s.index) if maxs else pd.Series(dtype=float, index=df_s.index)
            else:
                vmin, vmax = _ts_bounds(s)

        span = (vmax - vmin).replace(0.0, np.nan)
        u = (s - vmin) / span
        b_vals = (np.floor(u * self.bins).clip(lower=0.0, upper=float(self.bins - 1)) + 1.0).where(u.notna(), np.nan)
        df[self.output_col] = b_vals.reindex(df.index).astype("float64")
        return df

