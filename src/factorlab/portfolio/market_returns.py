import pandas as pd
from typing import Union, Dict, Any, List
from factorlab.core.base_transform import BaseTransform
from factorlab.core.utils.utils import to_dataframe


class MarketReturns(BaseTransform):
    """
    Factory for computing a market return series (a portfolio) from
    individual asset returns and corresponding weights.

    Delegates the work to specific aggregation classes (EW, MCW, etc.).
    """

    def __init__(self, method: str = "equal_weighted", **kwargs):
        # The factory itself inherits from BaseTransform
        super().__init__(name="MarketReturns", description="Calculates aggregated market portfolio returns.")
        self.method = method
        self.kwargs = kwargs

        self._method_map: Dict[str, Any] = {
            'equal_weighted': EqualWeightedMarketReturn,
            'generic_weighted': BaseWeightedMarketReturn,
        }

        if self.method not in self._method_map:
            raise ValueError(f"Invalid method '{self.method}', must be one of {list(self._method_map.keys())}")

        # transformer
        self._transformer = self._method_map[self.method](**self.kwargs)

    @property
    def inputs(self) -> List[str]:
        return self._transformer.inputs

    @property
    def output_col(self) -> str:
        return self._transformer.output_col

    def validate_inputs(self, df: pd.DataFrame) -> bool:
        return self._transformer.validate_inputs(df)

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> 'MarketReturns':
        """Fit the delegated market return transformer (may be stateless or stateful)."""
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._transformer.fit(df_input)
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """Apply the delegated market return aggregation."""
        if not self._is_fitted:
            raise RuntimeError("MarketReturns transformer must be fitted before transform()")
        return self._transformer.transform(X)


class BaseWeightedMarketReturn(BaseTransform):
    """
    Base class for market returns that aggregate using an existing weight column.
    Handles the core weighted sum and broadcasting to the MultiIndex (Time, AssetID).
    """

    def __init__(self, return_col: str = 'ret', weight_col: str = 'weight', output_col: str = 'market'):
        super().__init__(name="BaseWeightedMarketReturn",
                         description="Aggregates asset returns using a weight column.")
        self.return_col = return_col
        self.weight_col = weight_col
        self.output_col = output_col

    @property
    def inputs(self) -> List[str]:
        return [self.return_col, self.weight_col]

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> 'BaseWeightedMarketReturn':
        """Minimal fit implementation: validate inputs."""
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        import numpy as np

        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df = to_dataframe(X).copy()
        self.validate_inputs(df)

        ret_s = df[self.return_col].astype(float)
        w_s = df[self.weight_col].astype(float)
        valid = ret_s.notna() & w_s.notna()
        active_w = w_s.where(valid)
        weighted = active_w * ret_s.where(valid)

        if isinstance(df.index, pd.MultiIndex):
            num = weighted.groupby(level=0).sum(min_count=1)
            den = active_w.abs().groupby(level=0).sum(min_count=1)
            per_date = num / den.replace(0.0, np.nan)
            df[self.output_col] = df.index.get_level_values(0).map(per_date).to_numpy(dtype=float)
        else:
            df[self.output_col] = weighted

        return df


class EqualWeightedMarketReturn(BaseTransform):
    """
    Computes the Equal-Weighted (EW) market return.
    This is a stateless transformation.
    """

    def __init__(self, return_col: str = 'ret', output_col: str = 'market'):

        super().__init__(name="EqualWeightedMarketReturn", description="Calculates equal-weighted market returns.")
        self.return_col = return_col
        self.output_col = output_col

    @property
    def inputs(self) -> List[str]:
        """
        Required input columns.
        """
        return [self.return_col]

    def validate_inputs(self, df: pd.DataFrame) -> bool:
        import numpy as np

        if not isinstance(df.index, pd.MultiIndex) and self.return_col not in df.columns:
            num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != self.output_col]
            lower_cols = {str(c).lower() for c in num_cols}
            ohlcv_markers = {"open", "high", "low", "close", "volume", "vwap", "mkt_cap", "notional_value"}
            if not num_cols or bool(lower_cols & ohlcv_markers):
                raise ValueError(
                    f"Missing required columns for feature '{self.name}': {{{self.return_col!r}}}"
                )
            return True
        return super().validate_inputs(df)

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> 'EqualWeightedMarketReturn':
        """
        Minimal fit implementation for a stateless class.
        We only validate inputs and set the fitted flag.
        """
        df_input = to_dataframe(X)
        self.validate_inputs(df_input)
        self._is_fitted = True
        return self

    def transform(self, X: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """
        Computes the equal-weighted market return by averaging returns across all assets at each time step.
        """
        import numpy as np

        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df = to_dataframe(X).copy()
        self.validate_inputs(df)

        if isinstance(df.index, pd.MultiIndex):
            df[self.output_col] = df.groupby(level=0)[self.return_col].transform('mean')
        elif self.return_col in df.columns:
            df[self.output_col] = df[self.return_col].astype(float)
        else:
            num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != self.output_col]
            df[self.output_col] = df[num_cols].mean(axis=1)

        return df
