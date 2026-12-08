import pandas as pd
from typing import Union, List
from factorlab.core.base_transform import BaseTransform
from factorlab.core.utils.utils import to_dataframe


class Weights(BaseTransform):
    """
    Computes cross-sectional weights by normalizing a 'metric_col' (e.g., notional value, market cap)
    across assets at each time step.

    This is a stateless transformation.
    """

    def __init__(self,
                 metric_col: str,
                 output_col: str = 'weight',
                 lags: int = 1,
                 ):
        if isinstance(lags, bool) or int(lags) < 0:
            raise ValueError(f"lags must be a non-negative integer, got {lags}.")

        # Corrected name and description for generic weight calculation
        super().__init__(name="Weights",
                         description="Calculates causal asset weights based on a metric column.")
        self.metric_col = metric_col
        self.output_col = output_col
        self.lags = int(lags)

    @property
    def inputs(self) -> List[str]:

        return [self.metric_col]

    def validate_inputs(self, df: pd.DataFrame) -> bool:
        if not isinstance(df.index, pd.MultiIndex) and self.metric_col in df.columns:
            raise ValueError(
                "Weights requires a MultiIndex (date, ticker) panel (or wide multi-asset DataFrame) "
                "to compute cross-sectional weights without cross-time lookahead."
            )
        if not isinstance(df.index, pd.MultiIndex):
            import numpy as np
            num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != self.output_col]
            if len(num_cols) < 2:
                raise ValueError(
                    "Weights requires a MultiIndex (date, ticker) panel or a wide multi-asset DataFrame (>= 2 columns)."
                )
            return True
        return super().validate_inputs(df)

    def fit(self, X: Union[pd.Series, pd.DataFrame], y=None) -> 'Weights':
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
        Calculates weights = lagged_metric_value / total_lagged_metric_value, grouped by time.
        """
        import numpy as np

        if not self._is_fitted:
            raise RuntimeError(f"Transform '{self.name}' must be fitted before calling transform()")

        df = to_dataframe(X).copy()
        self.validate_inputs(df)

        if isinstance(df.index, pd.MultiIndex):
            s_sorted = df[self.metric_col].sort_index().astype(float).replace([np.inf, -np.inf], np.nan)
            metric_eff = s_sorted.groupby(level=1).shift(self.lags) if self.lags > 0 else s_sorted
            total_val = metric_eff.abs().groupby(level=0).transform(lambda g: g.sum(min_count=1))
            df[self.output_col] = (metric_eff / total_val.replace(0.0, np.nan)).reindex(df.index)
            return df

        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != self.output_col]
        wide = df[num_cols].sort_index().astype(float).replace([np.inf, -np.inf], np.nan)
        wide_eff = wide.shift(self.lags) if self.lags > 0 else wide
        row_tot = wide_eff.abs().sum(axis=1, min_count=1).replace(0.0, np.nan)
        return wide_eff.div(row_tot, axis=0).reindex(df.index)
