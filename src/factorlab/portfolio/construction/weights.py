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

        # Corrected name and description for generic weight calculation
        super().__init__(name="Weights",
                         description="Calculates causal asset weights based on a metric column.")
        self.metric_col = metric_col
        self.output_col = output_col
        self.lags = int(lags)

    @property
    def inputs(self) -> List[str]:

        return [self.metric_col]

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
            s_sorted = df[self.metric_col].sort_index().astype(float)
            n_dates = s_sorted.index.get_level_values(0).nunique()
            if self.lags > 0 and n_dates > self.lags:
                metric_eff = s_sorted.groupby(level=1).shift(self.lags)
            else:
                metric_eff = s_sorted
            total_val = metric_eff.abs().groupby(level=0).transform(lambda g: g.sum(min_count=1))
            weights = (metric_eff / total_val.replace(0.0, np.nan)).reindex(df.index)
        else:
            s_float = df[self.metric_col].astype(float)
            metric_eff = s_float.shift(self.lags) if (self.lags > 0 and len(s_float) > self.lags) else s_float
            tot = float(metric_eff.abs().sum())
            weights = metric_eff / (tot if tot > 0.0 else np.nan)

        df[self.output_col] = weights
        return df
