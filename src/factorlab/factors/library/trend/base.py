from abc import ABC, abstractmethod
import pandas as pd
from typing import Optional, List, Union
from factorlab.factors.base import Factor
from factorlab.features.transforms.dispersion import Dispersion
from factorlab.features.transforms.smoothing import WindowSmoother
from factorlab.features.transforms.returns import Returns
from factorlab.core.utils.utils import safe_divide, to_dataframe


class TrendFactor(Factor, ABC):
    """
    Abstract base class for trend factors in FactorLab.

    Provides a common framework for trend factor calculation, handling tasks
    like normalization, winsorization, and common pre-processing steps.

    Parameters
    ----------
    window_type : {'rolling', 'ewm'}, default 'ewm'
        Type of rolling window to use.
    window_size : int, default 30
        Rolling window size for calculations.
    scale : bool, default True
        Whether to scale the trend values.
    scale_method : {'std', 'variance', 'iqr', 'mad', 'range', 'atr'}, default 'std'
        Method to use for scaling.
    scaling_window : int, default 365
        Window size for scaling calculations.
    smooth : bool, default False
        Whether to apply smoothing to the price series.
    winsorize : float, optional
        Winsorization threshold if set.
    **kwargs :
        Additional keyword arguments for specific trend factor implementations.

    Notes
    -----
    Instance variables match the parameters. Use the class constructor to set
    them, and access them directly via attributes if needed.

    Examples
    --------
    >>> factor = PriceMomentum(window_size=20, scale=True)
    >>> factor.window_size
    20
    >>> factor.scale
    True
    """
    def __init__(self,
                 input_col: str = 'close',
                 window_type: str = "ewm",
                 window_size: int = 30,
                 scale: bool = True,
                 scaling_method: str = 'std',
                 scaling_window: int = 365,
                 smooth: bool = False,
                 winsorize: Optional[float] = None,
                 **kwargs):
        super().__init__(name=self.__class__.__name__,
                         description='Base class for trend factors.',
                         category='Trend')

        self.input_col = input_col
        self.window_type = window_type
        self.window_size = window_size
        self.scale = scale
        self.scaling_method = 'min_max' if scaling_method == 'range' else scaling_method
        self.scaling_window = scaling_window
        self.smooth = smooth
        self.winsorize = winsorize
        self.kwargs = kwargs
        self.return_transformer: Optional[Returns] = None
        self.scaler: Optional[Dispersion] = None
        self.smoother: Optional[WindowSmoother] = None

        if self.scale:
            if self.scaling_method == 'atr':
                self.return_transformer = None
                self.scaler = Dispersion(
                    output_col='scaling_factor',
                    method='atr',
                    window_type='rolling',
                    window_size=self.scaling_window
                )
            else:
                self.return_transformer = Returns(method='log', input_col=self.input_col, output_col='_trend_ret', lags=1)
                self.scaler = Dispersion(
                    input_col='_trend_ret',
                    output_col='scaling_factor',
                    method=self.scaling_method,
                    window_type='rolling',
                    window_size=self.scaling_window
                )

        if self.smooth:
            self.smoother = WindowSmoother(
                input_cols='trend',
                output_cols='trend_smooth',
                window_type=self.window_type,
                window_size=self.window_size
            )

    def _with_scale_inputs(self, base_inputs: List[str]) -> List[str]:
        cols = list(dict.fromkeys(base_inputs))
        if self.scale and self.scaler is not None and self.scaling_method == 'atr':
            for c in self.scaler.inputs:
                if c not in cols:
                    cols.append(c)
        return cols

    @property
    def inputs(self) -> List[str]:
        """
        Required input columns.
        Override in subclasses as needed.
        """
        return self._with_scale_inputs([self.input_col])

    def _prepare_scale_input(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.scaling_method == 'atr' or self.return_transformer is None:
            return df
        ret_col_attr = getattr(self, 'return_col', None)
        if ret_col_attr and ret_col_attr in df.columns:
            out = df.copy()
            out['_trend_ret'] = out[ret_col_attr]
            return out
        if self.input_col in {'ret', 'return', 'returns', 'total_ret', 'idio_ret'} and self.input_col in df.columns:
            out = df.copy()
            out['_trend_ret'] = out[self.input_col]
            return out
        price_col = self.input_col
        if price_col not in df.columns:
            for attr in ('close_col', 'target_col'):
                cand = getattr(self, attr, None)
                if cand and cand in df.columns:
                    price_col = cand
                    break
        if price_col in df.columns:
            rt = Returns(method='log', input_col=price_col, output_col='_trend_ret', lags=1)
            return rt.compute(df)
        if 'ret' in df.columns:
            out = df.copy()
            out['_trend_ret'] = out['ret']
            return out
        raise ValueError(f"Cannot compute return scaling for '{self.name}': missing '{self.input_col}' or 'ret'.")

    def fit(self, X: Union[pd.Series, pd.DataFrame], y: Optional[Union[pd.Series, pd.DataFrame]] = None):
        """
        Initializes and fits any internal transformers.
        """
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)

        if self.scale:
            returns_data = self._prepare_scale_input(df_input)
            self.scaler.fit(returns_data)

        if self.smooth and self.smoother is not None:
            self.smoother._is_fitted = True

        self._is_fitted = True
        return self

    @abstractmethod
    def _compute_trend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Abstract method to be implemented by subclasses.
        """
        raise NotImplementedError

    def _generate_name(self) -> str:
        """
        Generates a standardized name for the trend factor based on its parameters.
        """
        name_parts = [self.name]

        if hasattr(self, 'window_size') and self.window_size:
            name_parts.append(str(self.window_size))

        return "_".join(name_parts)

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df_input = to_dataframe(X).copy(deep=True)
        self.validate_inputs(df_input)
        return self._transform(df_input)

    def _transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        df = X

        # compute trend
        trend_df = self._compute_trend(df.copy())
        if isinstance(trend_df, pd.Series):
            trend_df = trend_df.to_frame('trend')
        elif 'trend' not in trend_df.columns:
            trend_df = trend_df.iloc[:, [-1]].rename(columns={trend_df.columns[-1]: 'trend'})
        else:
            trend_df = trend_df[['trend']]

        # scaling
        if self.scale:
            returns_data = self._prepare_scale_input(df)
            scaling_factor = self.scaler.transform(returns_data)
            trend_df = safe_divide(trend_df[['trend']], scaling_factor[['scaling_factor']])

        # smoothing
        if self.smooth:
            if not self.smoother._is_fitted:
                self.smoother._is_fitted = True
            trend_df = self.smoother.transform(trend_df)

        if self.winsorize is not None:
            trend_df = trend_df.clip(-self.winsorize, self.winsorize)

        # add to original df
        X[self._generate_name()] = trend_df.iloc[:, -1].reindex(X.index).astype("float64")

        return X
