import typing
import numpy as np
import pandas as pd
from pandas.core.groupby import DataFrameGroupBy
from typing import Any, Optional, Union

from factorlab.core.base_transform import BaseTransform
from factorlab.core.utils.utils import grouped, maybe_droplevel, to_dataframe


def _searchsorted_rank(values: np.ndarray, sorted_ref: np.ndarray, pct: bool = False) -> np.ndarray:
    """Causal rank against fitted reference distribution; exact match to pandas average rank in-sample."""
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
    ranks = np.where(right > left, (left + 1.0 + right) / 2.0, np.clip(left + 0.5, 1.0, float(n)))
    if pct:
        ranks = ranks / float(n)
    out[valid] = ranks
    return out


class Rank(BaseTransform):
    """
    Computes ranks or percentile ranks of values along a specified axis.

    Parameters
    ----------
    input_col : str, default 'close'
        The column containing the values to be ranked.
    axis : {'ts', 'cs'}, default 'ts'
        Direction of ranking, either time-series ('ts') or cross-section ('cs').
    percentile : bool, default False
        If True, returns percentile ranks (0-1); otherwise, ordinal ranks.
    window_type : {'fixed', 'rolling', 'expanding'}, default 'expanding'
        Windowing method used for time-series ranking.
    window_size : int, default 30
        Size of the window for rolling computations.
    min_periods : int, default 2
        Minimum observations required in window to produce a value.
    """

    def __init__(self,
                 input_col: str = 'close',
                 output_col: str = 'rank',
                 axis: str = 'ts',
                 percentile: bool = False,
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 2,
                 target_col: Optional[str] = None,
                 cs_cols: Optional[list[str]] = None):
        super().__init__(name="Rank", description="Ranks values along time or cross-section.")

        self.input_col = target_col if target_col is not None else input_col
        self.output_col = output_col
        self.axis = axis
        self.percentile = percentile
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods
        self.cs_cols = list(cs_cols) if cs_cols is not None else None

    @property
    def inputs(self):
        return [self.input_col]

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'Rank':
        """Fit transform: validates input and stores reference distribution for fixed ts ranking."""
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        if self.axis == 'ts' and self.window_type == 'fixed':
            s = df_input[self.input_col].astype("float64")
            if isinstance(df_input.index, pd.MultiIndex):
                self._fitted_params['sorted_ref'] = {
                    k: np.sort(g.dropna().to_numpy(dtype="float64"))
                    for k, g in s.groupby(level=1)
                }
            else:
                self._fitted_params['sorted_ref'] = np.sort(s.dropna().to_numpy(dtype="float64"))
        self._is_fitted = True
        return self

    def _get_ts_window_op(self, g: Union[pd.DataFrame, DataFrameGroupBy]) -> Any:
        """Helper to determine and initialize the correct window operation for time series."""
        if self.window_type == 'rolling':
            return g.rolling(window=self.window_size, min_periods=self.min_periods)
        elif self.window_type == 'expanding':
            return g.expanding(min_periods=self.min_periods)
        else:
            raise ValueError(f"Unsupported window type: {self.window_type} for axis 'ts'. "
                             f"Must be 'rolling', 'expanding', or 'fixed'.")

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """
        Public interface for applying the ranking transformation.
        Performs checks and prepares data before calling the internal _transform method.
        """
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        # validate and create copy
        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)

        # transform and return
        return self._transform(df_input)

    def _transform(self, df: typing.Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """Apply the ranking transformation."""
        multiindex = isinstance(df.index, pd.MultiIndex)

        # Time series ranking
        if self.axis == 'ts':
            if self.window_type == 'fixed':
                ref = self._fitted_params.get('sorted_ref', None)
                if ref is not None:
                    if multiindex and isinstance(ref, dict):
                        parts = []
                        for k, grp in df[[self.input_col]].groupby(level=1, sort=False):
                            arr = grp[self.input_col].to_numpy(dtype="float64")
                            ref_k = ref.get(k, np.empty(0, dtype="float64"))
                            parts.append(pd.Series(_searchsorted_rank(arr, ref_k, pct=self.percentile), index=grp.index))
                        res = pd.concat(parts).reindex(df.index) if parts else pd.Series(dtype="float64", index=df.index)
                        df[self.output_col] = res.astype("float64")
                        return df
                    elif not multiindex and isinstance(ref, np.ndarray):
                        arr = df[self.input_col].to_numpy(dtype="float64")
                        df[self.output_col] = _searchsorted_rank(arr, ref, pct=self.percentile)
                        return df
                    else:
                        raise ValueError("Index structure (MultiIndex vs SingleIndex) does not match fitted Rank parameters.")

            df_sub = df[[self.input_col]].sort_index()
            g = grouped(df_sub)

            if self.window_type == 'rolling':
                rank = g.rolling(window=self.window_size, min_periods=self.min_periods).rank(pct=self.percentile)
            elif self.window_type == 'expanding':
                rank = g.expanding(min_periods=self.min_periods).rank(pct=self.percentile)
            elif self.window_type == 'fixed':
                rank = g.rank(pct=self.percentile)
            else:
                raise ValueError(f"Unsupported window_type: {self.window_type}")

            rank = maybe_droplevel(rank, level=0)
            df[self.output_col] = rank[self.input_col].reindex(df.index).astype("float64")
            return df

        # Cross-sectional ranking
        elif self.axis == 'cs':
            if multiindex:
                df[self.output_col] = df.groupby(level=0)[self.input_col].rank(pct=self.percentile).astype("float64")
            else:
                if self.cs_cols is not None:
                    cols = [c for c in self.cs_cols if c in df.columns]
                else:
                    num_cols = list(df.select_dtypes(include=[np.number]).columns)
                    exclude = {self.output_col}
                    if self.input_col not in {"volume", "notional_value"}:
                        exclude.update({"volume", "notional_value"})
                    cols = [c for c in num_cols if c not in exclude]
                if self.input_col not in cols and self.input_col in df.columns:
                    cols.append(self.input_col)
                ranked = df[cols].rank(axis=1, pct=self.percentile)
                df[self.output_col] = ranked[self.input_col].astype("float64")
            return df

        else:
            raise ValueError(f"Unsupported axis: {self.axis}")
