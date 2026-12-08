import pandas as pd
import numpy as np
from typing import Union, Optional

from scipy.stats import boxcox, yeojohnson
from sklearn.preprocessing import PowerTransformer, power_transform

from factorlab.features.transforms.dispersion import (
    AverageTrueRange,
    StandardDeviation,
    InterquartileRange,
    MedianAbsoluteDeviation,
    MinMax
)
from factorlab.features.transforms.returns import Difference
from factorlab.core.utils.utils import to_dataframe, grouped, maybe_droplevel
from factorlab.core.base_transform import BaseTransform


def _empirical_pct_norm(values: np.ndarray, sorted_ref: np.ndarray) -> np.ndarray:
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


class Normalization(BaseTransform):
    """
    A factory class for applying various normalization transforms.
    This class acts as a facade, delegating the computation to the
    appropriate, specific normalization class.
    """
    def __init__(self,
                 method: str = 'zscore',
                 **kwargs):
        super().__init__(name='Normalization', description='A factory for various normalization methods.')
        self.method = method
        self.kwargs = kwargs

        self._method_map = {
            'zscore': ZScore,
            'z-score': ZScore,
            'robust_zscore': RobustZScore,
            'mod_zscore': ModZScore,
            'percentile': Percentile,
            'min_max': MinMaxScaler,
            'atr_scaler': ATRScaler,
            'power_transform': PowerTransform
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

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> 'Normalization':
        self._transformer.fit(X, y)
        self._fitted_params = self._transformer._fitted_params
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("Normalization transformer must be fitted before transform()")
        return self._transformer.transform(X)

    def compute(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        return super().compute(X)


class Center(BaseTransform):
    """Centers the data by subtracting a central tendency measure (mean, median, min, etc.)."""

    def __init__(self,
                 input_col: str = 'close',
                 output_col: str = 'center',
                 method: str = 'mean',
                 axis: str = 'ts',
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 1,
                 cs_cols: Optional[list[str]] = None):
        super().__init__(name="Center", description="Centers the data by subtracting a central tendency measure.")

        self.input_col = input_col
        self.output_col = output_col
        self.method = method
        self.axis = axis
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods
        self.cs_cols = cs_cols

    @property
    def inputs(self) -> list[str]:
        return [self.input_col]

    def _agg_series_or_group(self, obj):
        if callable(self.method):
            return obj.apply(self.method)
        return getattr(obj, self.method)()

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'Center':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        if self.axis == 'ts' and self.window_type == 'ewm' and self.method != 'mean':
            raise ValueError(f"Center(window_type='ewm') only supports method='mean', got {self.method!r}.")
        if self.axis == 'ts' and self.window_type == 'fixed':
            s = df_input[self.input_col]
            if isinstance(df_input.index, pd.MultiIndex):
                self._fitted_params['fixed_center'] = self._agg_series_or_group(s.groupby(level=1))
            else:
                self._fitted_params['fixed_center'] = float(self._agg_series_or_group(s))
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        df = X
        multiindex = isinstance(df.index, pd.MultiIndex)

        if self.axis == 'ts':
            if self.window_type == 'fixed':
                if 'fixed_center' not in self._fitted_params:
                    raise RuntimeError("Center(window_type='fixed') missing fitted parameters.")
                fc = self._fitted_params['fixed_center']
                if multiindex and isinstance(fc, pd.Series):
                    center_s = pd.Series(
                        df.index.get_level_values(1).map(fc).values,
                        index=df.index,
                        dtype="float64",
                    )
                elif not multiindex and not isinstance(fc, (pd.Series, pd.DataFrame, dict)):
                    center_s = float(fc)
                else:
                    raise ValueError("Index structure (MultiIndex vs SingleIndex) does not match fitted Center state.")

                df[self.output_col] = (df[self.input_col] - center_s).astype("float64")
                return df

            df_sub = df[[self.input_col]].sort_index()
            g = grouped(df_sub)

            if self.window_type == 'ewm':
                if self.method != 'mean':
                    raise ValueError(f"Center(window_type='ewm') only supports method='mean', got {self.method!r}.")
                center = g.ewm(span=self.window_size, min_periods=self.min_periods).mean()
            elif self.window_type == 'rolling':
                w = g.rolling(window=self.window_size, min_periods=self.min_periods)
                center = w.apply(self.method) if callable(self.method) else getattr(w, self.method)()
            elif self.window_type == 'expanding':
                w = g.expanding(min_periods=self.min_periods)
                center = w.apply(self.method) if callable(self.method) else getattr(w, self.method)()
            else:
                raise ValueError(f"Invalid window_type: {self.window_type}"
                                 f". Must be one of 'ewm', 'rolling', 'expanding', or 'fixed'.")

            center_s = maybe_droplevel(center[self.input_col], level=0).reindex(df.index)
            df[self.output_col] = (df[self.input_col] - center_s).astype("float64")
            return df

        elif self.axis == 'cs':
            if multiindex:
                center_s = df.groupby(level=0)[self.input_col].transform(self.method)
            else:
                if self.cs_cols is not None:
                    num_cols = [c for c in self.cs_cols if c in df.columns]
                else:
                    num_cols = [
                        c for c in df.select_dtypes(include=[np.number]).columns
                        if c != self.output_col and (self.input_col == 'volume' or c not in {'volume', 'notional_value'})
                    ]
                if callable(self.method):
                    center_s = df[num_cols].apply(self.method, axis=1)
                else:
                    center_s = getattr(df[num_cols], self.method)(axis=1)

            df[self.output_col] = (df[self.input_col] - center_s).astype("float64")
            return df

        else:
            raise ValueError(f"Invalid axis: {self.axis}. Must be 'ts' or 'cs'.")


class ZScore(BaseTransform):
    """Normalizes the data by computing the z-score."""

    def __init__(self,
                 input_col: str = 'close',
                 output_col: str = 'zscore',
                 axis: str = 'ts',
                 centering: bool = True,
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 2,
                 winsorize: Optional[float] = None):
        super().__init__(name="ZScore",
                         description="Normalizes the data by computing the z-score.")
        if winsorize is not None and float(winsorize) <= 0.0:
            raise ValueError("winsorize must be strictly positive when specified.")

        self.input_col = input_col
        self.output_col = output_col
        self.axis = axis
        self.centering = centering
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods
        self.winsorize = winsorize
        self._sync_children()

    def _sync_children(self) -> None:
        if self.winsorize is not None and float(self.winsorize) <= 0.0:
            raise ValueError("winsorize must be strictly positive when specified.")
        self.center_transformer = Center(input_col=self.input_col,
                                         output_col='center',
                                         axis=self.axis,
                                         method='mean',
                                         window_type=self.window_type,
                                         window_size=self.window_size,
                                         min_periods=self.min_periods)
        self.std_transformer = StandardDeviation(input_col=self.input_col,
                                                 output_col='std',
                                                 axis=self.axis,
                                                 window_type=self.window_type,
                                                 window_size=self.window_size,
                                                 min_periods=self.min_periods)

    @property
    def inputs(self) -> list[str]:
        return [self.input_col]

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'ZScore':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._sync_children()
        self.center_transformer.fit(df_input)
        self.std_transformer.fit(df_input)
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        df = X
        work = df[[self.input_col]].copy()

        if self.centering:
            work = self.center_transformer.transform(work)
        else:
            work['center'] = work[self.input_col].astype("float64")

        work = self.std_transformer.transform(work)
        z = (work['center'] / work['std'].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).astype("float64")

        if self.winsorize is not None:
            z = z.clip(lower=-self.winsorize, upper=self.winsorize)

        df[self.output_col] = z
        return df


class RobustZScore(BaseTransform):
    """Computes a robust z-score using median and IQR (Interquartile Range)."""

    def __init__(self,
                 input_col: str = 'close',
                 output_col: str = 'zscore',
                 axis: str = 'ts',
                 centering: bool = True,
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 1,
                 winsorize: Optional[float] = None):
        super().__init__(name="RobustZScore",
                         description="Computes a robust z-score using median and IQR.")
        if winsorize is not None and float(winsorize) <= 0.0:
            raise ValueError("winsorize must be strictly positive when specified.")

        self.input_col = input_col
        self.output_col = output_col
        self.axis = axis
        self.centering = centering
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods
        self.winsorize = winsorize
        self._sync_children()

    def _sync_children(self) -> None:
        if self.winsorize is not None and float(self.winsorize) <= 0.0:
            raise ValueError("winsorize must be strictly positive when specified.")
        self.center_transformer = Center(input_col=self.input_col,
                                         output_col='center',
                                         axis=self.axis,
                                         method='median',
                                         window_type=self.window_type,
                                         window_size=self.window_size,
                                         min_periods=self.min_periods)
        self.iqr_transformer = InterquartileRange(input_col=self.input_col,
                                                  output_col='iqr',
                                                  axis=self.axis,
                                                  window_type=self.window_type,
                                                  window_size=self.window_size,
                                                  min_periods=self.min_periods)

    @property
    def inputs(self) -> list[str]:
        return [self.input_col]

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'RobustZScore':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._sync_children()
        if self.centering:
            self.center_transformer.fit(df_input[[self.input_col]])
        self.iqr_transformer.fit(df_input[[self.input_col]])
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        df = X
        work = df[[self.input_col]].copy()

        if self.centering:
            work = self.center_transformer.transform(work)
        else:
            work['center'] = work[self.input_col].astype("float64")

        work = self.iqr_transformer.transform(work)
        rz = (work['center'] / work['iqr'].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).astype("float64")

        if self.winsorize is not None:
            rz = rz.clip(lower=-self.winsorize, upper=self.winsorize)

        df[self.output_col] = rz
        return df


class ModZScore(BaseTransform):
    """Computes the modified z-score using median and MAD (Median Absolute Deviation)."""

    def __init__(self,
                 input_col: str = 'close',
                 output_col: str = 'zscore',
                 axis: str = 'ts',
                 centering: bool = True,
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 1,
                 winsorize: Optional[float] = None):
        super().__init__(name="ModZScore",
                         description="Computes a modified z-score using median and MAD.")
        if winsorize is not None and float(winsorize) <= 0.0:
            raise ValueError("winsorize must be strictly positive when specified.")

        self.input_col = input_col
        self.output_col = output_col
        self.axis = axis
        self.centering = centering
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods
        self.winsorize = winsorize
        self._sync_children()

    def _sync_children(self) -> None:
        if self.winsorize is not None and float(self.winsorize) <= 0.0:
            raise ValueError("winsorize must be strictly positive when specified.")
        self.center_transformer = Center(input_col=self.input_col,
                                         output_col='center',
                                         axis=self.axis,
                                         method='median',
                                         window_type=self.window_type,
                                         window_size=self.window_size,
                                         min_periods=self.min_periods)
        self.mad_transformer = MedianAbsoluteDeviation(input_col=self.input_col,
                                                       output_col='mad',
                                                       axis=self.axis,
                                                       window_type=self.window_type,
                                                       window_size=self.window_size,
                                                       min_periods=self.min_periods)

    @property
    def inputs(self) -> list[str]:
        return [self.input_col]

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'ModZScore':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._sync_children()
        if self.centering:
            self.center_transformer.fit(df_input[[self.input_col]])
        self.mad_transformer.fit(df_input[[self.input_col]])
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        df = X
        work = df[[self.input_col]].copy()

        if self.centering:
            work = self.center_transformer.transform(work)
        else:
            work['center'] = work[self.input_col].astype("float64")

        work = self.mad_transformer.transform(work)
        mz = (work['center'] / work['mad'].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).astype("float64")

        if self.winsorize is not None:
            mz = mz.clip(lower=-self.winsorize, upper=self.winsorize)

        df[self.output_col] = mz
        return df


class Percentile(BaseTransform):
    """Computes the specified percentile over a time series or cross-section."""

    def __init__(self,
                 input_col: str = 'close',
                 output_col: str = 'percentile',
                 axis: str = 'ts',
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 1):
        super().__init__(name="Percentile",
                         description="Computes percentile rank over time series or cross-section.")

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
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'Percentile':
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

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        df = X
        multiindex = isinstance(df.index, pd.MultiIndex)

        if self.axis == 'ts':
            if self.window_type == 'fixed':
                if 'sorted_ref' not in self._fitted_params:
                    raise RuntimeError("Percentile(window_type='fixed') missing fitted parameters.")
                ref = self._fitted_params['sorted_ref']
                if multiindex and isinstance(ref, dict):
                    parts = []
                    for k, grp in df[[self.input_col]].groupby(level=1, sort=False):
                        arr = grp[self.input_col].to_numpy(dtype="float64")
                        ref_k = ref.get(k, np.empty(0, dtype="float64"))
                        parts.append(pd.Series(_empirical_pct_norm(arr, ref_k), index=grp.index))
                    res_s = pd.concat(parts).reindex(df.index) if parts else pd.Series(dtype="float64", index=df.index)
                    df[self.output_col] = res_s.astype("float64")
                    return df
                elif not multiindex and isinstance(ref, np.ndarray):
                    arr = df[self.input_col].to_numpy(dtype="float64")
                    df[self.output_col] = _empirical_pct_norm(arr, ref)
                    return df
                raise ValueError("Index structure (MultiIndex vs SingleIndex) does not match fitted Percentile state.")

            df_sub = df[[self.input_col]].sort_index()
            g = grouped(df_sub)

            if self.window_type == 'rolling':
                res = g.rolling(window=self.window_size, min_periods=self.min_periods).rank(pct=True)
            elif self.window_type == 'expanding':
                res = g.expanding(min_periods=self.min_periods).rank(pct=True)
            else:
                raise ValueError(f"Unsupported window type: {self.window_type}")

            res = maybe_droplevel(res, level=0)
            df[self.output_col] = res[self.input_col].reindex(df.index).astype("float64")
            return df

        elif self.axis == 'cs':
            if not multiindex:
                raise ValueError("Cross-sectional percentile ('cs') requires a MultiIndex DataFrame.")
            df[self.output_col] = df.groupby(level=0)[self.input_col].rank(pct=True).astype("float64")
            return df

        else:
            raise ValueError(f"Unsupported axis: {self.axis}")


class MinMaxScaler(BaseTransform):
    """Scales the data to [0, 1] over rolling/expanding/cross-sectional windows or fitted bounds."""

    def __init__(self,
                 input_col: str = 'close',
                 output_col: str = 'min_max_scaled',
                 axis: str = 'ts',
                 centering: bool = True,
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 1,
                 clip: bool = False):
        super().__init__(name="MinMaxScaler", description="Scales the data to a specified range.")

        self.input_col = input_col
        self.output_col = output_col
        self.axis = axis
        self.centering = centering
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods
        self.clip = bool(clip)
        self._sync_children()

    def _sync_children(self) -> None:
        self.center_transformer = Center(input_col=self.input_col,
                                         output_col='center',
                                         axis=self.axis,
                                         method='min',
                                         window_type=self.window_type,
                                         window_size=self.window_size,
                                         min_periods=self.min_periods)
        self.range_transformer = MinMax(input_col=self.input_col,
                                        output_col='range',
                                        axis=self.axis,
                                        window_type=self.window_type,
                                        window_size=self.window_size,
                                        min_periods=self.min_periods)

    @property
    def inputs(self) -> list[str]:
        return [self.input_col]

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'MinMaxScaler':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._sync_children()
        if self.centering:
            self.center_transformer.fit(df_input[[self.input_col]])
        self.range_transformer.fit(df_input[[self.input_col]])
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: Union[pd.DataFrame, pd.Series]) -> pd.DataFrame:
        df = X
        work = df[[self.input_col]].copy()

        if self.centering:
            work = self.center_transformer.transform(work)
        else:
            work['center'] = work[self.input_col].astype("float64")

        work = self.range_transformer.transform(work)

        mm = (work['center'] / work['range'].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).astype("float64")
        if self.centering:
            if self.clip or self.axis == 'cs' or self.window_type != 'fixed':
                mm = mm.clip(lower=0.0, upper=1.0)
            else:
                # Guard only floating-point roundoff around [0, 1] while preserving true OOS excursions
                mm = mm.where(~((mm > -1e-12) & (mm < 0.0)), 0.0)
                mm = mm.where(~((mm > 1.0) & (mm < 1.0 + 1e-12)), 1.0)

        df[self.output_col] = mm
        return df


class ATRScaler(BaseTransform):
    """Scales the data using the Average True Range (ATR)."""

    def __init__(self,
                 input_col: str = 'close',
                 output_col: str = 'atr_scaled',
                 centering: bool = True,
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 1,
                 high_col: str = 'high',
                 low_col: str = 'low',
                 close_col: str = 'close'):
        super().__init__(name="ATRScaler", description="Scales the data using the Average True Range (ATR).")

        self.input_col = input_col
        self.output_col = output_col
        self.centering = centering
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods
        self.high_col = high_col
        self.low_col = low_col
        self.close_col = close_col
        self._sync_children()

    def _sync_children(self) -> None:
        self._diff_transformer = Difference(input_col=self.input_col,
                                            output_col='diff')
        self.center_transformer = Center(input_col='diff',
                                         output_col='center',
                                         method='median',
                                         window_type=self.window_type,
                                         window_size=self.window_size,
                                         min_periods=self.min_periods)
        self.atr_transformer = AverageTrueRange(high_col=self.high_col,
                                                low_col=self.low_col,
                                                close_col=self.close_col,
                                                output_col='atr',
                                                window_type=self.window_type,
                                                window_size=self.window_size,
                                                min_periods=self.min_periods)

    @property
    def inputs(self) -> list[str]:
        return list(dict.fromkeys([self.input_col] + self.atr_transformer.inputs))

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'ATRScaler':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._sync_children()
        work = df_input[self.inputs].copy(deep=True)
        diff_df = self._diff_transformer.fit_transform(work)
        if self.centering:
            self.center_transformer.fit(diff_df[['diff']])
        self.atr_transformer.fit(work)
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: Union[pd.DataFrame, pd.Series]) -> pd.DataFrame:
        df = X
        work = df[self.inputs].copy()

        work = self._diff_transformer.transform(work)

        if self.centering:
            center_df = self.center_transformer.transform(work[['diff']].copy())
            center_s = center_df['center']
        else:
            center_s = work['diff'].astype("float64")

        atr_df = self.atr_transformer.transform(df[self.atr_transformer.inputs].copy())
        df[self.output_col] = (center_s / atr_df['atr'].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).astype("float64")

        return df


class PowerTransform(BaseTransform):
    """Applies power transforms ('box-cox' or 'yeo-johnson') to time series or cross-sectional data."""

    def __init__(self,
                 input_col: str = 'zscore',
                 output_col: str = 'power_zscore',
                 method: str = 'box-cox',
                 axis: str = 'ts',
                 window_type: str = 'expanding',
                 window_size: int = 30,
                 min_periods: int = 2,
                 adjustment: float = 1e-6):
        super().__init__(name="PowerTransform", description=f"Applies {method} transformation.")

        self.input_col = input_col
        self.output_col = output_col
        self.method = method
        self.axis = axis
        self.window_type = window_type
        self.window_size = window_size
        self.min_periods = min_periods
        self.adjustment = adjustment

    @property
    def inputs(self) -> list[str]:
        return [self.input_col]

    def _fit_single_pt(self, arr: np.ndarray):
        valid = np.isfinite(arr)
        min_req = max(2, int(self.min_periods))
        if int(valid.sum()) < min_req:
            return None
        v = arr[valid]
        if np.nanstd(v) == 0.0:
            return None
        min_v = float(np.min(v))
        if self.method == 'box-cox':
            v_in = (v - min_v + self.adjustment).reshape(-1, 1)
        else:
            v_in = v.reshape(-1, 1)
        pt = PowerTransformer(method=self.method, standardize=True)
        pt.fit(v_in)
        return (pt, min_v)

    def _apply_fitted_pt(self, arr: np.ndarray, fitted_entry) -> np.ndarray:
        out = np.full(arr.shape[0], np.nan, dtype="float64")
        if fitted_entry is None:
            return out
        pt, min_v = fitted_entry
        valid = np.isfinite(arr)
        if not np.any(valid):
            return out
        v = arr[valid]
        if self.method == 'box-cox':
            v_in = np.maximum(v - min_v + self.adjustment, self.adjustment).reshape(-1, 1)
        else:
            v_in = v.reshape(-1, 1)
        out[valid] = pt.transform(v_in).ravel()
        return out

    def _safe_window_pt(self, arr: np.ndarray) -> np.ndarray:
        out = np.full(arr.shape[0], np.nan, dtype="float64")
        valid = np.isfinite(arr)
        min_req = max(2, int(self.min_periods))
        if int(valid.sum()) < min_req:
            return out
        v = arr[valid]
        if np.std(v) == 0.0:
            out[valid] = 0.0
            return out
        try:
            if self.method == 'box-cox':
                yt, _ = boxcox(v - np.min(v) + self.adjustment)
            elif self.method == 'yeo-johnson':
                yt, _ = yeojohnson(v)
            else:
                yt = power_transform(v.reshape(-1, 1), method=self.method, standardize=True).ravel()
                out[valid] = yt
                return out
            sd = float(np.std(yt))
            out[valid] = (yt - float(np.mean(yt))) / sd if sd > 0.0 else 0.0
        except Exception:
            v_in = (v - np.min(v) + self.adjustment).reshape(-1, 1) if self.method == 'box-cox' else v.reshape(-1, 1)
            out[valid] = power_transform(v_in, method=self.method, standardize=True).ravel()
        return out

    def fit(self,
            X: Union[pd.Series, pd.DataFrame],
            y: Optional[Union[pd.Series, pd.DataFrame]] = None) -> 'PowerTransform':
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._fitted_params.clear()
        if self.axis == 'ts' and self.window_type == 'fixed':
            s = df_input[self.input_col].sort_index()
            if isinstance(df_input.index, pd.MultiIndex):
                self._fitted_params['pt_map'] = {
                    k: self._fit_single_pt(g.to_numpy(dtype="float64"))
                    for k, g in s.groupby(level=1)
                }
            else:
                self._fitted_params['pt_single'] = self._fit_single_pt(s.to_numpy(dtype="float64"))
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _batch_clean_pt_last(self, windows: np.ndarray) -> np.ndarray:
        """Vectorized exact Box-Cox / Yeo-Johnson MLE standardized last-element evaluation on clean non-constant (M, K) windows."""
        m_win, k_len = windows.shape
        if self.method == 'box-cox':
            x_pos = windows - windows.min(axis=1, keepdims=True) + self.adjustment
            log_x = np.log(x_pos)
            log_coef = log_x.sum(axis=1)

            def _eval(lmb: np.ndarray):
                lc = lmb[:, None]
                near0 = np.abs(lc) < 1e-7
                y = np.where(near0, log_x, np.expm1(np.clip(lc * log_x, -600.0, 600.0)) / np.where(near0, 1.0, lc))
                var = np.var(y, axis=1)
                llf = (lmb - 1.0) * log_coef - (k_len / 2.0) * np.log(np.maximum(var, 1e-300))
                return y, llf
        else:
            pos = windows >= 0.0
            log_p = np.where(pos, np.log1p(np.maximum(windows, 0.0)), 0.0)
            log_n = np.where(~pos, np.log1p(np.maximum(-windows, 0.0)), 0.0)
            log_coef = log_p.sum(axis=1) - log_n.sum(axis=1)

            def _eval(lmb: np.ndarray):
                lc = lmb[:, None]
                tm = 2.0 - lc
                near0 = np.abs(lc) < 1e-7
                near2 = np.abs(tm) < 1e-7
                yp = np.where(near0, log_p, np.expm1(np.clip(lc * log_p, -600.0, 600.0)) / np.where(near0, 1.0, lc))
                yn = -np.where(near2, log_n, np.expm1(np.clip(tm * log_n, -600.0, 600.0)) / np.where(near2, 1.0, tm))
                y = np.where(pos, yp, yn)
                var = np.var(y, axis=1)
                llf = (lmb - 1.0) * log_coef - (k_len / 2.0) * np.log(np.maximum(var, 1e-300))
                return y, llf

        phi = (np.sqrt(5.0) - 1.0) / 2.0
        a = np.full(m_win, -5.0, dtype="float64")
        b = np.full(m_win, 5.0, dtype="float64")
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        _, fc = _eval(c)
        _, fd = _eval(d)
        for _ in range(46):
            go_left = fc > fd
            a_next = np.where(go_left, a, c)
            b_next = np.where(go_left, d, b)
            c_next = np.where(go_left, b_next - phi * (b_next - a_next), d)
            d_next = np.where(go_left, c, a_next + phi * (b_next - a_next))
            a, b, c, d = a_next, b_next, c_next, d_next
            _, fc = _eval(c)
            _, fd = _eval(d)

        lmb_opt = 0.5 * (a + b)
        y_opt, _ = _eval(lmb_opt)
        mu = y_opt.mean(axis=1)
        sd = y_opt.std(axis=1)
        out = np.where(sd > 0.0, (y_opt[:, -1] - mu) / sd, 0.0)

        edge_idx = np.where((np.abs(lmb_opt) > 4.95) | (~np.isfinite(out)))[0]
        for idx in edge_idx:
            out[idx] = self._safe_window_pt(windows[idx])[-1]
        return out

    def _transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        df = X[[self.input_col]].sort_index()
        multiindex = isinstance(df.index, pd.MultiIndex)
        min_req = max(2, int(self.min_periods))

        if self.axis == 'ts':
            if self.window_type == 'fixed':
                if multiindex and 'pt_map' not in self._fitted_params:
                    raise ValueError("Index structure (MultiIndex vs SingleIndex) does not match fitted PowerTransform state.")
                if (not multiindex) and 'pt_single' not in self._fitted_params:
                    raise ValueError("Index structure (MultiIndex vs SingleIndex) does not match fitted PowerTransform state.")

            def _transform_1d(s: pd.Series, ticker_key=None) -> pd.Series:
                arr = s.to_numpy(dtype="float64")
                n = len(arr)
                if self.window_type == 'rolling':
                    res = np.full(n, np.nan, dtype="float64")
                    for i in range(min_req, min(self.window_size, n + 1)):
                        w = arr[:i]
                        if np.isfinite(w[-1]):
                            res[i - 1] = self._safe_window_pt(w)[-1]
                    if n >= self.window_size and self.window_size >= min_req and self.method in {'box-cox', 'yeo-johnson'}:
                        wins = np.lib.stride_tricks.sliding_window_view(arr, self.window_size)
                        all_fin = np.all(np.isfinite(wins), axis=1)
                        non_const = np.ptp(np.where(np.isfinite(wins), wins, 0.0), axis=1) > 0.0
                        fast_mask = all_fin & non_const
                        out_w = np.full(len(wins), np.nan, dtype="float64")
                        if np.any(fast_mask):
                            out_w[fast_mask] = self._batch_clean_pt_last(wins[fast_mask])
                        slow_idx = np.where((~fast_mask) & np.isfinite(wins[:, -1]))[0]
                        for idx in slow_idx:
                            out_w[idx] = self._safe_window_pt(wins[idx])[-1]
                        res[self.window_size - 1:] = out_w
                    elif n >= self.window_size:
                        for i in range(self.window_size, n + 1):
                            w = arr[i - self.window_size:i]
                            if np.isfinite(w[-1]):
                                res[i - 1] = self._safe_window_pt(w)[-1]
                    return pd.Series(res, index=s.index, dtype="float64")
                elif self.window_type == 'expanding':
                    res = np.full(n, np.nan, dtype="float64")
                    for i in range(min_req, n + 1):
                        w = arr[:i]
                        if np.isfinite(w[-1]):
                            res[i - 1] = self._safe_window_pt(w)[-1]
                    return pd.Series(res, index=s.index, dtype="float64")
                elif self.window_type == 'fixed':
                    if ticker_key is not None:
                        entry = self._fitted_params['pt_map'].get(ticker_key)
                        return pd.Series(self._apply_fitted_pt(arr, entry), index=s.index, dtype="float64")
                    return pd.Series(self._apply_fitted_pt(arr, self._fitted_params['pt_single']), index=s.index, dtype="float64")
                else:
                    raise ValueError(f"Unsupported window_type: {self.window_type}")

            if multiindex:
                parts = [_transform_1d(grp[self.input_col], ticker_key=k) for k, grp in df.groupby(level=1, sort=False)]
                res_s = pd.concat(parts).reindex(X.index) if parts else pd.Series(dtype="float64", index=X.index)
            else:
                res_s = _transform_1d(df[self.input_col]).reindex(X.index)

            X[self.output_col] = res_s.astype("float64")
            return X

        elif self.axis == 'cs':
            if not multiindex:
                raise ValueError("Cross-sectional power transformation ('cs') requires a MultiIndex DataFrame.")

            parts = []
            for _, grp in df.groupby(level=0, sort=False):
                arr = grp[self.input_col].to_numpy(dtype="float64")
                parts.append(pd.Series(self._safe_window_pt(arr), index=grp.index, dtype="float64"))
            res_s = pd.concat(parts).reindex(X.index) if parts else pd.Series(dtype="float64", index=X.index)
            X[self.output_col] = res_s.astype("float64")
            return X

        else:
            raise ValueError(f"Unsupported axis: {self.axis}")
