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
        """Required input columns for this transform, delegated to the specific return transformer."""
        return self._transformer.inputs

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> 'Dispersion':
        """Fit the delegated return transformer. For stateless transforms, marks as fitted."""
        self._transformer.fit(X, y)
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """Apply the delegated return transformation."""
        if not self._is_fitted:
            raise RuntimeError("Returns transformer must be fitted before transform()")
        return self._transformer.transform(X)


class StandardDeviation(BaseTransform):
    """
    Computes the standard deviation (volatility) over time series or cross-section.

    Standard Deviation is a measure of the dispersion of a set of values from its mean.
    This is a stateless transform and is fully compatible with the
    fit/transform/fit_transform API for pipeline chaining.

    Parameters
    ----------
    input_col: str, default 'ret'
        Returns column to use when computing standard deviation.
    output_col: str, default 'std'
        Name of the output column to store the computed standard deviation.
    axis: str, {'ts', 'cs'}, default 'ts'
        Axis over which to compute the standard deviation:
        'ts' (time series): Rolling, expanding, or fixed standard deviation per asset.
        'cs' (cross-section): Standard deviation across assets at each point in time.
    window_type: str, {'ewm', 'rolling', 'expanding', 'fixed'}, default 'rolling'
        Type of window to apply the standard deviation calculation over for 'ts' axis.
        'fixed' computes standard deviation over the entire time series.
    window_size: int, default 30
        Size of the window for rolling computations. Ignored if window_type is 'expanding' or 'fixed'.
    min_periods: int, default 2
        Minimum number of observations in the window required to have a value.
    """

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
        """Fit transform: validates input and stores fixed-window parameters if applicable."""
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
        """Helper to determine and initialize the correct window operation for time series."""
        if self.window_type == 'ewm':
            return g.ewm(span=self.window_size, min_periods=self.min_periods)
        elif self.window_type == 'rolling':
            return g.rolling(window=self.window_size, min_periods=self.min_periods)
        elif self.window_type == 'expanding':
            return g.expanding(min_periods=self.min_periods)
        else:
            raise ValueError(f"Unsupported window type: {self.window_type} for axis 'ts'. "
                             f"Must be 'rolling', 'expanding', or 'fixed'.")

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """
        Public interface for applying the standard deviation transformation.
        Performs checks and prepares data before calling the internal _transform method.
        """
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Core logic to apply the standard deviation transformation and append the new feature."""
        df = X
        multiindex = isinstance(df.index, pd.MultiIndex)

        if self.axis == 'ts':
            if self.window_type == 'fixed':
                if 'fixed_std' in self._fitted_params:
                    fitted_val = self._fitted_params['fixed_std']
                    if multiindex and isinstance(fitted_val, pd.Series):
                        df[self.output_col] = pd.Series(
                            df.index.get_level_values(1).map(fitted_val).values,
                            index=df.index,
                            dtype="float64",
                        )
                    else:
                        df[self.output_col] = float(fitted_val)
                elif multiindex:
                    fixed_std_series = df.groupby(level=1)[self.input_col].std()
                    df[self.output_col] = pd.Series(
                        df.index.get_level_values(1).map(fixed_std_series).values,
                        index=df.index,
                        dtype="float64",
                    )
                else:
                    df[self.output_col] = float(df[self.input_col].std())
                return df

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
    """
    Computes quantiles over time series or cross-section.
    """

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
        """Fit transform: validates input and stores fixed-window parameters if applicable."""
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        if self.axis == 'ts' and self.window_type == 'fixed':
            if isinstance(df_input.index, pd.MultiIndex):
                self._fitted_params['fixed_q'] = df_input.groupby(level=1)[self.input_col].quantile(self.q)
            else:
                self._fitted_params['fixed_q'] = float(df_input[self.input_col].quantile(self.q))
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
                if 'fixed_q' in self._fitted_params:
                    fitted_val = self._fitted_params['fixed_q']
                    if multiindex and isinstance(fitted_val, pd.Series):
                        df[self.output_col] = pd.Series(
                            df.index.get_level_values(1).map(fitted_val).values,
                            index=df.index,
                            dtype="float64",
                        )
                    else:
                        df[self.output_col] = float(fitted_val)
                elif multiindex:
                    fixed_q_series = df.groupby(level=1)[self.input_col].quantile(self.q)
                    df[self.output_col] = pd.Series(
                        df.index.get_level_values(1).map(fixed_q_series).values,
                        index=df.index,
                        dtype="float64",
                    )
                else:
                    df[self.output_col] = float(df[self.input_col].quantile(self.q))
                return df

            df_sub = df[[self.input_col]].sort_index()
            g = grouped(df_sub)
            window_op = self._get_ts_window_op(g)
            quant_df = window_op.quantile(self.q)
            res = maybe_droplevel(quant_df[self.input_col], level=0)
            X[self.output_col] = res.reindex(df.index).astype("float64")
            return X

        elif self.axis == 'cs':
            if not multiindex:
                raise ValueError("Cross-sectional standard deviation ('cs') requires a MultiIndex DataFrame.")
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
        """Fit transform: validates input and stores fixed-window parameters if applicable."""
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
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
        elif self.window_type == 'ewm':
            return g.rolling(window=self.window_size, min_periods=self.min_periods)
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
                if 'fixed_iqr' in self._fitted_params:
                    fitted_val = self._fitted_params['fixed_iqr']
                    if multiindex and isinstance(fitted_val, pd.Series):
                        df[self.output_col] = pd.Series(
                            df.index.get_level_values(1).map(fitted_val).values,
                            index=df.index,
                            dtype="float64",
                        )
                    else:
                        df[self.output_col] = float(fitted_val)
                elif multiindex:
                    q75 = df.groupby(level=1)[self.input_col].quantile(0.75)
                    q25 = df.groupby(level=1)[self.input_col].quantile(0.25)
                    iqr_series = (q75 - q25) / 1.349
                    df[self.output_col] = pd.Series(
                        df.index.get_level_values(1).map(iqr_series).values,
                        index=df.index,
                        dtype="float64",
                    )
                else:
                    iqr_val = df[self.input_col].quantile(0.75) - df[self.input_col].quantile(0.25)
                    df[self.output_col] = float(iqr_val / 1.349)

                return df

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
        """Fit transform: validates input and stores fixed-window parameters if applicable."""
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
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

    def _get_ts_window_op(self, g: Union[pd.DataFrame, DataFrameGroupBy]) -> Any:
        if self.window_type in ('rolling', 'ewm'):
            return g.rolling(window=self.window_size, min_periods=self.min_periods)
        elif self.window_type == 'expanding':
            return g.expanding(min_periods=self.min_periods)
        else:
            raise ValueError(f"Unsupported window type: {self.window_type} for axis 'ts'. "
                             f"Must be 'rolling', 'expanding', or 'fixed'.")

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X
        multiindex = isinstance(df.index, pd.MultiIndex)

        if self.axis == 'ts':
            if self.window_type == 'fixed':
                if 'fixed_mad' in self._fitted_params:
                    fitted_val = self._fitted_params['fixed_mad']
                    if multiindex and isinstance(fitted_val, pd.Series):
                        df[self.output_col] = pd.Series(
                            df.index.get_level_values(1).map(fitted_val).values,
                            index=df.index,
                            dtype="float64",
                        )
                    else:
                        df[self.output_col] = float(fitted_val)
                elif multiindex:
                    med = df.groupby(level=1)[self.input_col].median()
                    med_mapped = pd.Series(df.index.get_level_values(1).map(med).values, index=df.index, dtype="float64")
                    abs_dev_series = (df[self.input_col] - med_mapped).abs()
                    mad_series = abs_dev_series.groupby(level=1).median() / self._norm_factor
                    df[self.output_col] = pd.Series(
                        df.index.get_level_values(1).map(mad_series).values,
                        index=df.index,
                        dtype="float64",
                    )
                else:
                    abs_dev_series = (df[self.input_col] - df[self.input_col].median()).abs()
                    mad_val = abs_dev_series.median()
                    df[self.output_col] = float(mad_val / self._norm_factor)

                return df

            df_sub = df[[self.input_col]].sort_index()
            g = grouped(df_sub)
            window_op = self._get_ts_window_op(g)
            median_windowed = window_op[self.input_col].median()
            median_realigned = maybe_droplevel(median_windowed, level=0).reindex(df_sub.index)

            abs_dev_df = (df_sub[self.input_col] - median_realigned).abs().to_frame(self.input_col)
            g_abs_dev = grouped(abs_dev_df)

            if self.window_type in ('rolling', 'ewm'):
                mad_df = g_abs_dev.rolling(window=self.window_size, min_periods=self.min_periods).median()
            else:
                mad_df = g_abs_dev.expanding(min_periods=self.min_periods).median()

            mad_result = maybe_droplevel(mad_df[self.input_col], level=0)
            X[self.output_col] = (mad_result.reindex(df.index) / self._norm_factor).astype("float64")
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
    """
    Computes the variance over time series or cross-section.
    """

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
        """Fit transform: validates input and stores fixed-window parameters if applicable."""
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
                if 'fixed_var' in self._fitted_params:
                    fitted_val = self._fitted_params['fixed_var']
                    if multiindex and isinstance(fitted_val, pd.Series):
                        df[self.output_col] = pd.Series(
                            df.index.get_level_values(1).map(fitted_val).values,
                            index=df.index,
                            dtype="float64",
                        )
                    else:
                        df[self.output_col] = float(fitted_val)
                elif multiindex:
                    fixed_var_series = df.groupby(level=1)[self.input_col].var()
                    df[self.output_col] = pd.Series(
                        df.index.get_level_values(1).map(fixed_var_series).values,
                        index=df.index,
                        dtype="float64",
                    )
                else:
                    df[self.output_col] = float(df[self.input_col].var())

                return df

            df_sub = df[[self.input_col]].sort_index()
            g = grouped(df_sub)
            window_op = self._get_ts_window_op(g)
            var_df = window_op.var()
            res = maybe_droplevel(var_df[self.input_col], level=0)
            X[self.output_col] = res.reindex(df.index).astype("float64")
            return X

        elif self.axis == 'cs':
            if not multiindex:
                raise ValueError("Cross-sectional standard deviation ('cs') requires a MultiIndex DataFrame.")
            X[self.output_col] = df.groupby(level=0)[self.input_col].transform('var').astype("float64")
            return X

        else:
            raise ValueError(f"Unsupported axis: {self.axis}. Must be 'ts' (time series) or 'cs' (cross-section).")


class MinMax(BaseTransform):
    """
    Computes the range (max - min) over time series or cross-section.
    """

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
        """Fit transform: validates input and stores fixed-window parameters if applicable."""
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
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
        if self.window_type in ('rolling', 'ewm'):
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
                if 'fixed_range' in self._fitted_params:
                    fitted_val = self._fitted_params['fixed_range']
                    if multiindex and isinstance(fitted_val, pd.Series):
                        df[self.output_col] = pd.Series(
                            df.index.get_level_values(1).map(fitted_val).values,
                            index=df.index,
                            dtype="float64",
                        )
                    else:
                        X[self.output_col] = float(fitted_val)
                elif multiindex:
                    max_vals = df.groupby(level=1)[self.input_col].max()
                    min_vals = df.groupby(level=1)[self.input_col].min()
                    range_vals = max_vals - min_vals
                    df[self.output_col] = pd.Series(
                        df.index.get_level_values(1).map(range_vals).values,
                        index=df.index,
                        dtype="float64",
                    )
                else:
                    range_vals = df[self.input_col].max() - df[self.input_col].min()
                    X[self.output_col] = float(range_vals)

                return X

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
    """
    Computes the Average True Range (ATR) over a time series using OHLC data.
    """

    def __init__(self,
                 open_col: str = 'open',
                 high_col: str = 'high',
                 low_col: str = 'low',
                 close_col: str = 'close',
                 output_col: str = 'atr',
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 1):
        super().__init__(name="AverageTrueRange", description="Computes Average True Range (ATR) from OHLC data.")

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
        """Required input columns for this transform."""
        return [self.open_col, self.high_col, self.low_col, self.close_col]

    def _compute_tr(self, df_sorted: pd.DataFrame) -> pd.Series:
        is_multi = isinstance(df_sorted.index, pd.MultiIndex)
        high = df_sorted[self.high_col]
        low = df_sorted[self.low_col]
        close = df_sorted[self.close_col]
        prev_close = close.groupby(level=1).shift(1) if is_multi else close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    def fit(self, X: Union[pd.Series, pd.DataFrame], y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'AverageTrueRange':
        """Fit transform: validates input and stores fixed-window ATR if applicable."""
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

    def _transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df = X
        is_multi = isinstance(df.index, pd.MultiIndex)
        df_sorted = df[[self.high_col, self.low_col, self.close_col]].sort_index()
        tr = self._compute_tr(df_sorted)
        g = grouped(tr.to_frame('tr'))

        if self.window_type == 'ewm':
            res = g.ewm(span=self.window_size, min_periods=self.min_periods).mean()
        elif self.window_type == 'rolling':
            res = g.rolling(window=self.window_size, min_periods=self.min_periods).mean()
        elif self.window_type == 'expanding':
            res = g.expanding(min_periods=self.min_periods).mean()
        elif self.window_type == 'fixed':
            if 'fixed_atr' in self._fitted_params:
                fitted_val = self._fitted_params['fixed_atr']
                if is_multi and isinstance(fitted_val, pd.Series):
                    df[self.output_col] = pd.Series(
                        df.index.get_level_values(1).map(fitted_val).values,
                        index=df.index,
                        dtype="float64",
                    )
                else:
                    df[self.output_col] = float(fitted_val)
            else:
                res_fixed = g.mean().tr
                if is_multi:
                    df[self.output_col] = pd.Series(
                        df.index.get_level_values(1).map(res_fixed).values,
                        index=df.index,
                        dtype="float64",
                    )
                else:
                    df[self.output_col] = float(res_fixed)
            return df
        else:
            raise ValueError(f"Unsupported window type: {self.window_type}")

        atr = maybe_droplevel(res, level=0)
        df[self.output_col] = atr.tr.reindex(df.index).astype("float64")
        return df
