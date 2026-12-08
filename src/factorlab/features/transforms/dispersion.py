import numpy as np
import pandas as pd
from pandas.core.groupby import DataFrameGroupBy
from typing import Union, Optional, Any

from factorlab.core.utils.utils import to_dataframe, grouped, maybe_droplevel
from factorlab.core.base_transform import BaseTransform


class Dispersion(BaseTransform):
    """
    A factory class for applying various dispersion/risk transforms.
    This class acts as a facade, delegating the computation to the
    appropriate, specific dispersion class.

    Notes
    -----
    This factory class retains the `compute` method for backward compatibility
    and simplicity, as it delegates instantiation and transformation to the
    specific, individual dispersion classes (e.g., StandardDeviation).
    """

    def __init__(self,
                 method: str = 'std',
                 **kwargs):
        super().__init__(name="Dispersion", description="A factory for various dispersion measures.")
        self.method = method
        self.kwargs = kwargs

        # Map method names to their corresponding classes
        self._method_map = {
            'std': StandardDeviation,
            'variance': Variance,
            'iqr': InterquartileRange,
            'mad': MedianAbsoluteDeviation,
            'min_max': MinMax,
            'quantile': Quantile,
            'atr': AverageTrueRange,
        }

        if self.method not in self._method_map:
            raise ValueError(f"Invalid method '{self.method}', must be one of {list(self._method_map.keys())}")

        self._transformer = self._method_map[self.method](**self.kwargs)

    @property
    def inputs(self) -> list[str]:
        return self._transformer.inputs

    @property
    def output_col(self) -> str:
        return self._transformer.output_col

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> 'Dispersion':
        self._transformer.fit(X, y)
        self._fitted_params = self._transformer._fitted_params
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("Dispersion transformer must be fitted before transform()")
        return self._transformer.transform(X)


def _apply_fixed_dispersion(df: pd.DataFrame, output_col: str, fitted_val: Any, multiindex: bool) -> pd.DataFrame:
    if multiindex and isinstance(fitted_val, pd.Series):
        df[output_col] = pd.Series(
            df.index.get_level_values(1).map(fitted_val).values,
            index=df.index,
            dtype="float64",
        )
    elif not multiindex and not isinstance(fitted_val, (pd.Series, pd.DataFrame, dict)):
        df[output_col] = float(fitted_val)
    else:
        raise ValueError("Index structure (MultiIndex vs SingleIndex) does not match fitted dispersion parameters.")
    return df


def _compute_1d_window_mad(arr: np.ndarray, window_type: str, window_size: int, min_periods: int, norm_factor: float) -> np.ndarray:
    """Exact causal per-window Median Absolute Deviation: median_{s in W_t} |x_s - median(W_t)| / norm_factor."""
    import numpy as np
    from numpy.lib.stride_tricks import sliding_window_view

    n = len(arr)
    out = np.full(n, np.nan, dtype="float64")
    min_p = max(1, int(min_periods))

    if window_type == "rolling":
        w = max(1, int(window_size))
        for i in range(min_p - 1, min(w - 1, n)):
            sub = arr[: i + 1]
            v = sub[np.isfinite(sub)]
            if len(v) >= min_p:
                out[i] = float(np.median(np.abs(v - np.median(v)))) / norm_factor
        if n >= w:
            wins = sliding_window_view(arr, w)
            all_fin = np.all(np.isfinite(wins), axis=1)
            if np.any(all_fin):
                clean_w = wins[all_fin]
                meds = np.median(clean_w, axis=1, keepdims=True)
                mads = np.median(np.abs(clean_w - meds), axis=1) / norm_factor
                tail = np.full(len(wins), np.nan, dtype="float64")
                tail[all_fin] = mads
            else:
                tail = np.full(len(wins), np.nan, dtype="float64")
            for idx in np.where(~all_fin)[0]:
                v = wins[idx][np.isfinite(wins[idx])]
                if len(v) >= min_p:
                    tail[idx] = float(np.median(np.abs(v - np.median(v)))) / norm_factor
            out[w - 1 :] = tail
        return out

    if window_type == "expanding":
        for i in range(min_p - 1, n):
            sub = arr[: i + 1]
            v = sub[np.isfinite(sub)]
            if len(v) >= min_p:
                out[i] = float(np.median(np.abs(v - np.median(v)))) / norm_factor
        return out

    raise ValueError(
        f"Unsupported window type: {window_type} for MedianAbsoluteDeviation. Must be 'rolling', 'expanding', or 'fixed'."
    )


class StandardDeviation(BaseTransform):
    """Computes the standard deviation (volatility) over time series or cross-section."""

    def __init__(self,
                 input_col: str = 'ret',
                 output_col: str = 'std',
                 axis: str = 'ts',
                 window_type: str = 'rolling',
                 window_size: int = 30,
                 min_periods: int = 2):
        super().__init__(name="StandardDeviation",
                         description="Computes standard deviation (volatility) over time series or cross-section.")

        self.input_col = input_col
        self.output_col = output_col
        self.axis = axis
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods

    @property
    def inputs(self) -> list[str]:
        return [self.input_col]

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'StandardDeviation':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        if self.axis == 'ts' and self.window_type == 'fixed':
            if isinstance(df_input.index, pd.MultiIndex):
                self._fitted_params['fixed_std'] = df_input.groupby(level=1)[self.input_col].std()
            else:
                self._fitted_params['fixed_std'] = float(df_input[self.input_col].std())
        self._is_fitted = True
        return self

    def _get_ts_window_op(self, g: Union[pd.DataFrame, DataFrameGroupBy]) -> Any:
        if self.window_type == 'ewm':
            return g.ewm(span=self.window_size, min_periods=self.min_periods)
        elif self.window_type == 'rolling':
            return g.rolling(window=self.window_size, min_periods=self.min_periods)
        elif self.window_type == 'expanding':
            return g.expanding(min_periods=self.min_periods)
        else:
            raise ValueError(f"Unsupported window type: {self.window_type} for axis 'ts'. "
                             f"Must be 'ewm', 'rolling', 'expanding', or 'fixed'.")

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X
        multiindex = isinstance(df.index, pd.MultiIndex)

        if self.axis == 'ts':
            if self.window_type == 'fixed':
                if 'fixed_std' not in self._fitted_params:
                    raise RuntimeError("StandardDeviation(window_type='fixed') missing fitted parameters.")
                return _apply_fixed_dispersion(df, self.output_col, self._fitted_params['fixed_std'], multiindex)

            df_sub = df[[self.input_col]].sort_index()
            g = grouped(df_sub)
            window_op = self._get_ts_window_op(g)
            std_df = window_op.std()
            res = maybe_droplevel(std_df[self.input_col], level=0)
            X[self.output_col] = res.reindex(df.index).astype("float64")
            return X

        elif self.axis == 'cs':
            if not multiindex:
                raise ValueError("Cross-sectional standard deviation ('cs') requires a MultiIndex DataFrame.")
            X[self.output_col] = df.groupby(level=0)[self.input_col].transform('std').astype("float64")
            return X

        else:
            raise ValueError(f"Unsupported axis: {self.axis}. Must be 'ts' (time series) or 'cs' (cross-section).")


class Quantile(BaseTransform):
    """Computes quantiles over time series or cross-section."""

    def __init__(self,
                 input_col: str = 'ret',
                 output_col: str = 'quantile',
                 q: float = 0.5,
                 axis: str = 'ts',
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 1):
        super().__init__(name="Quantile", description="Computes quantiles over time series or cross-section.")

        self.input_col = input_col
        self.output_col = output_col
        self.q = q
        self.axis = axis
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods

    @property
    def inputs(self) -> list[str]:
        return [self.input_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'Quantile':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        if self.axis == 'ts' and self.window_type == 'ewm':
            raise ValueError("window_type='ewm' is not supported for Quantile; use 'rolling', 'expanding', or 'fixed'.")
        if self.axis == 'ts' and self.window_type == 'fixed':
            if isinstance(df_input.index, pd.MultiIndex):
                self._fitted_params['fixed_q'] = df_input.groupby(level=1)[self.input_col].quantile(self.q)
            else:
                self._fitted_params['fixed_q'] = float(df_input[self.input_col].quantile(self.q))
        self._is_fitted = True
        return self

    def _get_ts_window_op(self, g: Union[pd.DataFrame, DataFrameGroupBy]) -> Any:
        if self.window_type == 'rolling':
            return g.rolling(window=self.window_size, min_periods=self.min_periods)
        elif self.window_type == 'expanding':
            return g.expanding(min_periods=self.min_periods)
        else:
            raise ValueError(f"Unsupported window type: {self.window_type} for axis 'ts'. "
                             f"Must be 'rolling', 'expanding', or 'fixed'.")

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X
        multiindex = isinstance(df.index, pd.MultiIndex)

        if self.axis == 'ts':
            if self.window_type == 'fixed':
                if 'fixed_q' not in self._fitted_params:
                    raise RuntimeError("Quantile(window_type='fixed') missing fitted parameters.")
                return _apply_fixed_dispersion(df, self.output_col, self._fitted_params['fixed_q'], multiindex)

            df_sub = df[[self.input_col]].sort_index()
            g = grouped(df_sub)
            window_op = self._get_ts_window_op(g)
            quant_df = window_op.quantile(self.q)
            res = maybe_droplevel(quant_df[self.input_col], level=0)
            X[self.output_col] = res.reindex(df.index).astype("float64")
            return X

        elif self.axis == 'cs':
            if not multiindex:
                raise ValueError("Cross-sectional quantile ('cs') requires a MultiIndex DataFrame.")
            X[self.output_col] = df.groupby(level=0)[self.input_col].transform('quantile', q=self.q).astype("float64")
            return X

        else:
            raise ValueError(f"Unsupported axis: {self.axis}. Must be 'ts' (time series) or 'cs' (cross-section).")


class InterquartileRange(BaseTransform):
    """
    Computes the interquartile range (IQR) over time series or cross-section,
    normalized to approximate standard deviation (IQR / 1.349).
    """

    def __init__(self,
                 input_col: str = 'ret',
                 output_col: str = 'iqr',
                 axis: str = 'ts',
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 1):
        super().__init__(name="IQR",
                         description="Computes interquartile range (IQR) over time series or cross-section.")

        self.input_col = input_col
        self.output_col = output_col
        self.axis = axis
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods

    @property
    def inputs(self) -> list[str]:
        return [self.input_col]

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'InterquartileRange':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        if self.axis == 'ts' and self.window_type == 'ewm':
            raise ValueError("window_type='ewm' is not supported for InterquartileRange; use 'rolling', 'expanding', or 'fixed'.")
        if self.axis == 'ts' and self.window_type == 'fixed':
            if isinstance(df_input.index, pd.MultiIndex):
                q75 = df_input.groupby(level=1)[self.input_col].quantile(0.75)
                q25 = df_input.groupby(level=1)[self.input_col].quantile(0.25)
                self._fitted_params['fixed_iqr'] = (q75 - q25) / 1.349
            else:
                iqr_val = df_input[self.input_col].quantile(0.75) - df_input[self.input_col].quantile(0.25)
                self._fitted_params['fixed_iqr'] = float(iqr_val / 1.349)
        self._is_fitted = True
        return self

    def _get_ts_window_op(self, g: Union[pd.DataFrame, DataFrameGroupBy]) -> Any:
        if self.window_type == 'rolling':
            return g.rolling(window=self.window_size, min_periods=self.min_periods)
        elif self.window_type == 'expanding':
            return g.expanding(min_periods=self.min_periods)
        else:
            raise ValueError(f"Unsupported window type: {self.window_type} for axis 'ts'. "
                             f"Must be 'rolling', 'expanding', or 'fixed'.")

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X
        multiindex = isinstance(df.index, pd.MultiIndex)

        if self.axis == 'ts':
            if self.window_type == 'fixed':
                if 'fixed_iqr' not in self._fitted_params:
                    raise RuntimeError("InterquartileRange(window_type='fixed') missing fitted parameters.")
                return _apply_fixed_dispersion(df, self.output_col, self._fitted_params['fixed_iqr'], multiindex)

            df_sub = df[[self.input_col]].sort_index()
            g = grouped(df_sub)
            window_op = self._get_ts_window_op(g)

            q75 = window_op[self.input_col].quantile(0.75)
            q25 = window_op[self.input_col].quantile(0.25)
            iqr_df = (q75 - q25) / 1.349

            res = maybe_droplevel(iqr_df, level=0)
            X[self.output_col] = res.reindex(df.index).astype("float64")
            return X

        elif self.axis == 'cs':
            if not multiindex:
                raise ValueError("Cross-sectional IQR ('cs') requires a MultiIndex DataFrame.")

            q75 = df.groupby(level=0)[self.input_col].transform('quantile', q=0.75)
            q25 = df.groupby(level=0)[self.input_col].transform('quantile', q=0.25)

            iqr_series = (q75 - q25) / 1.349
            X[self.output_col] = iqr_series.astype("float64")
            return X

        else:
            raise ValueError(f"Unsupported axis: {self.axis}. Must be 'ts' (time series) or 'cs' (cross-section).")


class MedianAbsoluteDeviation(BaseTransform):
    """
    Computes the median absolute deviation (MAD) over time series or cross-section,
    normalized to approximate standard deviation (MAD / 0.6745).
    """

    def __init__(self,
                 input_col: str = 'ret',
                 output_col: str = 'mad',
                 axis: str = 'ts',
                 window_type: str = 'rolling',
                 window_size: int = 30,
                 min_periods: int = 1):
        super().__init__(name="MedianAbsoluteDeviation",
                         description="Computes median absolute deviation (MAD) over time series or cross-section.")

        self.input_col = input_col
        self.output_col = output_col
        self.axis = axis
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods
        self._norm_factor = 0.6745

    @property
    def inputs(self) -> list[str]:
        return [self.input_col]

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'MedianAbsoluteDeviation':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        if self.axis == 'ts' and self.window_type == 'ewm':
            raise ValueError("window_type='ewm' is not supported for MedianAbsoluteDeviation; use 'rolling', 'expanding', or 'fixed'.")
        if self.axis == 'ts' and self.window_type == 'fixed':
            if isinstance(df_input.index, pd.MultiIndex):
                med = df_input.groupby(level=1)[self.input_col].median()
                med_mapped = pd.Series(df_input.index.get_level_values(1).map(med).values, index=df_input.index, dtype="float64")
                abs_dev = (df_input[self.input_col] - med_mapped).abs()
                self._fitted_params['fixed_mad'] = abs_dev.groupby(level=1).median() / self._norm_factor
            else:
                abs_dev = (df_input[self.input_col] - df_input[self.input_col].median()).abs()
                self._fitted_params['fixed_mad'] = float(abs_dev.median() / self._norm_factor)
        self._is_fitted = True
        return self

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X
        multiindex = isinstance(df.index, pd.MultiIndex)

        if self.axis == 'ts':
            if self.window_type == 'fixed':
                if 'fixed_mad' not in self._fitted_params:
                    raise RuntimeError("MedianAbsoluteDeviation(window_type='fixed') missing fitted parameters.")
                return _apply_fixed_dispersion(df, self.output_col, self._fitted_params['fixed_mad'], multiindex)

            if self.window_type == 'ewm':
                raise ValueError("window_type='ewm' is not supported for MedianAbsoluteDeviation; use 'rolling', 'expanding', or 'fixed'.")

            df_sub = df[[self.input_col]].sort_index()
            if multiindex:
                parts = []
                for _, grp in df_sub.groupby(level=1, sort=False):
                    vals = _compute_1d_window_mad(
                        grp[self.input_col].to_numpy(dtype="float64"),
                        self.window_type,
                        self.window_size,
                        self.min_periods,
                        self._norm_factor,
                    )
                    parts.append(pd.Series(vals, index=grp.index, dtype="float64"))
                mad_result = pd.concat(parts) if parts else pd.Series(dtype="float64", index=df_sub.index)
            else:
                vals = _compute_1d_window_mad(
                    df_sub[self.input_col].to_numpy(dtype="float64"),
                    self.window_type,
                    self.window_size,
                    self.min_periods,
                    self._norm_factor,
                )
                mad_result = pd.Series(vals, index=df_sub.index, dtype="float64")

            X[self.output_col] = mad_result.reindex(df.index).astype("float64")
            return X

        elif self.axis == 'cs':
            if not multiindex:
                raise ValueError("Cross-sectional MAD ('cs') requires a MultiIndex DataFrame.")

            median_series = df.groupby(level=0)[self.input_col].transform('median')
            abs_dev_series = (df[self.input_col] - median_series).abs()
            mad_series = abs_dev_series.groupby(level=0).transform('median')
            X[self.output_col] = (mad_series / self._norm_factor).astype("float64")
            return X

        else:
            raise ValueError(f"Unsupported axis: {self.axis}. Must be 'ts' (time series) or 'cs' (cross-section).")

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)


class Variance(BaseTransform):
    """Computes the variance over time series or cross-section."""

    def __init__(self,
                 input_col: str = 'ret',
                 output_col: str = 'var',
                 axis: str = 'ts',
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 1):
        super().__init__(name="Variance", description="Computes variance over time series or cross-section.")

        self.input_col = input_col
        self.output_col = output_col
        self.axis = axis
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods

    @property
    def inputs(self) -> list[str]:
        return [self.input_col]

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'Variance':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        if self.axis == 'ts' and self.window_type == 'fixed':
            if isinstance(df_input.index, pd.MultiIndex):
                self._fitted_params['fixed_var'] = df_input.groupby(level=1)[self.input_col].var()
            else:
                self._fitted_params['fixed_var'] = float(df_input[self.input_col].var())
        self._is_fitted = True
        return self

    def _get_ts_window_op(self, g: Union[pd.DataFrame, DataFrameGroupBy]) -> Any:
        if self.window_type == 'ewm':
            return g.ewm(span=self.window_size, min_periods=self.min_periods)
        if self.window_type == 'rolling':
            return g.rolling(window=self.window_size, min_periods=self.min_periods)
        elif self.window_type == 'expanding':
            return g.expanding(min_periods=self.min_periods)
        else:
            raise ValueError(f"Unsupported window type: {self.window_type} for axis 'ts'. "
                             f"Must be 'ewm', 'rolling', 'expanding', or 'fixed'.")

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X
        multiindex = isinstance(df.index, pd.MultiIndex)

        if self.axis == 'ts':
            if self.window_type == 'fixed':
                if 'fixed_var' not in self._fitted_params:
                    raise RuntimeError("Variance(window_type='fixed') missing fitted parameters.")
                return _apply_fixed_dispersion(df, self.output_col, self._fitted_params['fixed_var'], multiindex)

            df_sub = df[[self.input_col]].sort_index()
            g = grouped(df_sub)
            window_op = self._get_ts_window_op(g)
            var_df = window_op.var()
            res = maybe_droplevel(var_df[self.input_col], level=0)
            X[self.output_col] = res.reindex(df.index).astype("float64")
            return X

        elif self.axis == 'cs':
            if not multiindex:
                raise ValueError("Cross-sectional variance ('cs') requires a MultiIndex DataFrame.")
            X[self.output_col] = df.groupby(level=0)[self.input_col].transform('var').astype("float64")
            return X

        else:
            raise ValueError(f"Unsupported axis: {self.axis}. Must be 'ts' (time series) or 'cs' (cross-section).")


class MinMax(BaseTransform):
    """Computes the range (max - min) over time series or cross-section."""

    def __init__(self,
                 input_col: str = 'ret',
                 output_col: str = 'range',
                 axis: str = 'ts',
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 1):
        super().__init__(name="Range", description="Computes range (max - min) over time series or cross-section.")

        self.input_col = input_col
        self.output_col = output_col
        self.axis = axis
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods

    @property
    def inputs(self) -> list[str]:
        return [self.input_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'MinMax':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        if self.axis == 'ts' and self.window_type == 'ewm':
            raise ValueError("window_type='ewm' is not supported for MinMax; use 'rolling', 'expanding', or 'fixed'.")
        if self.axis == 'ts' and self.window_type == 'fixed':
            if isinstance(df_input.index, pd.MultiIndex):
                self._fitted_params['fixed_range'] = (
                    df_input.groupby(level=1)[self.input_col].max() - df_input.groupby(level=1)[self.input_col].min()
                )
            else:
                self._fitted_params['fixed_range'] = float(
                    df_input[self.input_col].max() - df_input[self.input_col].min()
                )
        self._is_fitted = True
        return self

    def _get_ts_window_op(self, g: Union[pd.DataFrame, DataFrameGroupBy]) -> Any:
        if self.window_type == 'rolling':
            return g.rolling(window=self.window_size, min_periods=self.min_periods)
        elif self.window_type == 'expanding':
            return g.expanding(min_periods=self.min_periods)
        else:
            raise ValueError(f"Unsupported window type: {self.window_type} for axis 'ts'. "
                             f"Must be 'rolling', 'expanding', or 'fixed'.")

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X
        multiindex = isinstance(df.index, pd.MultiIndex)

        if self.axis == 'ts':
            if self.window_type == 'fixed':
                if 'fixed_range' not in self._fitted_params:
                    raise RuntimeError("MinMax(window_type='fixed') missing fitted parameters.")
                return _apply_fixed_dispersion(df, self.output_col, self._fitted_params['fixed_range'], multiindex)

            df_sub = df[[self.input_col]].sort_index()
            g = grouped(df_sub)
            window_op = self._get_ts_window_op(g)

            max_vals = window_op[self.input_col].max()
            min_vals = window_op[self.input_col].min()
            range_vals = max_vals - min_vals

            res = maybe_droplevel(range_vals, level=0)
            X[self.output_col] = res.reindex(df.index).astype("float64")
            return X

        elif self.axis == 'cs':
            if not multiindex:
                raise ValueError("Cross-sectional MinMax ('cs') requires a MultiIndex DataFrame.")

            max_vals = df.groupby(level=0)[self.input_col].transform('max')
            min_vals = df.groupby(level=0)[self.input_col].transform('min')
            range_vals = max_vals - min_vals

            X[self.output_col] = range_vals.astype("float64")
            return X

        else:
            raise ValueError(f"Unsupported axis: {self.axis}. Must be 'ts' (time series) or 'cs' (cross-section).")


class AverageTrueRange(BaseTransform):
    """Computes the Average True Range (ATR) over a time series using HLC data."""

    def __init__(self,
                 open_col: str = 'open',
                 high_col: str = 'high',
                 low_col: str = 'low',
                 close_col: str = 'close',
                 output_col: str = 'atr',
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 1):
        super().__init__(name="AverageTrueRange", description="Computes Average True Range (ATR) from HLC data.")

        self.open_col = open_col
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col
        self.output_col = output_col
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods

    @property
    def inputs(self) -> list[str]:
        return [self.high_col, self.low_col, self.close_col]

    def _compute_tr(self, df_sorted: pd.DataFrame) -> pd.Series:
        import numpy as np

        is_multi = isinstance(df_sorted.index, pd.MultiIndex)
        high = df_sorted[self.high_col].astype("float64")
        low = df_sorted[self.low_col].astype("float64")
        close = df_sorted[self.close_col].astype("float64")
        prev_close = close.groupby(level=1).shift(1) if is_multi else close.shift(1)
        valid_hl = high.notna() & low.notna() & (high >= low)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.where(valid_hl, np.nan)

    def fit(self, X: Union[pd.Series, pd.DataFrame], y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'AverageTrueRange':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        if self.window_type == 'fixed':
            df_sorted = df_input[[self.high_col, self.low_col, self.close_col]].sort_index()
            tr = self._compute_tr(df_sorted)
            if isinstance(df_sorted.index, pd.MultiIndex):
                self._fitted_params['fixed_atr'] = tr.groupby(level=1).mean()
            else:
                self._fitted_params['fixed_atr'] = float(tr.mean())
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df = X
        is_multi = isinstance(df.index, pd.MultiIndex)
        if self.window_type == 'fixed':
            if 'fixed_atr' not in self._fitted_params:
                raise RuntimeError("AverageTrueRange(window_type='fixed') missing fitted parameters.")
            return _apply_fixed_dispersion(df, self.output_col, self._fitted_params['fixed_atr'], is_multi)

        df_sorted = df[[self.high_col, self.low_col, self.close_col]].sort_index()
        tr = self._compute_tr(df_sorted)
        g = grouped(tr.to_frame('tr'))

        if self.window_type == 'ewm':
            res = g.ewm(span=self.window_size, min_periods=self.min_periods).mean()
        elif self.window_type == 'rolling':
            res = g.rolling(window=self.window_size, min_periods=self.min_periods).mean()
        elif self.window_type == 'expanding':
            res = g.expanding(min_periods=self.min_periods).mean()
        else:
            raise ValueError(f"Unsupported window type: {self.window_type}")

        atr = maybe_droplevel(res, level=0)
        df[self.output_col] = atr.tr.reindex(df.index).astype("float64")
        return df

